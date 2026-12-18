// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The turn of the pictures against the map.
//!
//! The screen of a phone held sideways still reads its pictures the way it
//! is built. A picture drawn upright is turned by the system on the GPU, one
//! more pass over every pixel of every frame, and one drawn turned already
//! goes to the screen as it is. On the Pixel 10a, panning in landscape, that
//! saves a tenth of the GPU's power and a sixth of the memory's, and it
//! costs a phone held upright nothing that its power rails show.
//!
//! The map knows nothing of it. Every shader is given an entry of its own
//! around the one it was written with (`turn_the_entries`): the vertices'
//! places are turned as they leave, the fragments' places are turned back as
//! they come. The turn is a push constant, so the pipelines are the same for
//! every side of the phone.

use naga::{AddressSpace, ArraySize, BinaryOperator, Binding, BuiltIn, Expression, Function, FunctionArgument, GlobalVariable, Handle, Module, Scalar, ShaderStage, Span, Statement, SwizzleComponent, Type, TypeInner, VectorSize};

/// How far the picture is turned clockwise from upright.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Turn {
    #[default]
    None,
    Quarter,
    Half,
    ThreeQuarters,
}

/// What the shaders are told of the turn: two vectors of four floats.
pub const TURN_BYTES: u32 = 32;

impl Turn {
    /// The size of the picture that shows `size` upright, and the other way round.
    pub fn size(self, (width, height): (u32, u32)) -> (u32, u32) {
        match self {
            Turn::None | Turn::Half => (width, height),
            Turn::Quarter | Turn::ThreeQuarters => (height, width),
        }
    }

    /// The push constant for a picture `width` by `height`. The first vector
    /// turns clip space, whose y goes up: the two columns of the matrix. It
    /// also turns a pixel's place back, whose y goes down, and the second
    /// vector is then added.
    pub fn constants(self, (width, height): (u32, u32)) -> [f32; 8] {
        let (cos, sin) = match self {
            Turn::None => (1.0, 0.0),
            Turn::Quarter => (0.0, 1.0),
            Turn::Half => (-1.0, 0.0),
            Turn::ThreeQuarters => (0.0, -1.0),
        };
        let (width, height) = (width as f32, height as f32);
        // Where the corner the upright picture starts at lies from its own corner.
        let offset = match self {
            Turn::None => [0.0, 0.0],
            Turn::Quarter => [0.0, width],
            Turn::Half => [width, height],
            Turn::ThreeQuarters => [height, 0.0],
        };
        [cos, -sin, sin, cos, offset[0], offset[1], 0.0, 0.0]
    }
}

/// Where a value carries the place: it is the place, or a member of a structure.
enum Place {
    Whole,
    Member(u32),
}

fn place_in(module: &Module, ty: Handle<Type>, binding: Option<&Binding>) -> Option<Place> {
    let is_place = |binding: Option<&Binding>| matches!(binding, Some(Binding::BuiltIn(BuiltIn::Position { .. })));
    if is_place(binding) {
        return Some(Place::Whole);
    }
    match &module.types[ty].inner {
        TypeInner::Struct { members, .. } => members.iter().position(|member| is_place(member.binding.as_ref())).map(|member| Place::Member(member as u32)),
        _ => None,
    }
}

/// Gives every entry point of `module` that says or reads a place one of the
/// same name around it, which turns the place.
pub fn turn_the_entries(module: &mut Module) {
    let vector = module.types.insert(Type { name: None, inner: TypeInner::Vector { size: VectorSize::Quad, scalar: Scalar::F32 } }, Span::UNDEFINED);
    let two = ArraySize::Constant(const { std::num::NonZeroU32::new(2).unwrap() });
    let pair = module.types.insert(Type { name: None, inner: TypeInner::Array { base: vector, size: two, stride: 16 } }, Span::UNDEFINED);
    let mut turn = None;
    for index in 0..module.entry_points.len() {
        let entry = &module.entry_points[index];
        let is_turned = match entry.stage {
            ShaderStage::Vertex => entry.function.result.as_ref().is_some_and(|result| place_in(module, result.ty, result.binding.as_ref()).is_some()),
            ShaderStage::Fragment => entry.function.arguments.iter().any(|argument| place_in(module, argument.ty, argument.binding.as_ref()).is_some()),
            _ => false,
        };
        if !is_turned {
            continue;
        }
        let turn = *turn.get_or_insert_with(|| {
            let variable = GlobalVariable { name: Some("pictureTurn".to_owned()), space: AddressSpace::Immediate, binding: None, ty: pair, init: None, memory_decorations: Default::default() };
            module.global_variables.append(variable, Span::UNDEFINED)
        });
        let stage = module.entry_points[index].stage;
        let mut written = std::mem::take(&mut module.entry_points[index].function);
        let outer = Function { name: written.name.clone(), arguments: written.arguments.clone(), result: written.result.clone(), diagnostic_filter_leaf: written.diagnostic_filter_leaf, ..Default::default() };
        for argument in &mut written.arguments {
            argument.binding = None;
        }
        if let Some(result) = &mut written.result {
            result.binding = None;
        }
        let written = module.functions.append(written, Span::UNDEFINED);
        module.entry_points[index].function = Wrapper { module, turn, vector, function: outer }.build(stage, written);
    }
}

/// What makes a place another, by the push constant's two vectors.
type Turning<W> = fn(&mut W, Handle<Expression>, [Handle<Expression>; 2]) -> Handle<Expression>;

/// The entry being put round the one that was written.
struct Wrapper<'a> {
    module: &'a Module,
    turn: Handle<GlobalVariable>,
    vector: Handle<Type>,
    function: Function,
}

impl Wrapper<'_> {
    fn build(mut self, stage: ShaderStage, written: Handle<Function>) -> Function {
        let given = self.function.arguments.clone();
        let mut arguments: Vec<_> = (0..given.len()).map(|index| self.add(Expression::FunctionArgument(index as u32))).collect();
        if stage == ShaderStage::Fragment {
            for (value, FunctionArgument { ty, binding, .. }) in arguments.iter_mut().zip(&given) {
                *value = self.with_turned_place(*value, *ty, binding.as_ref(), Self::back);
            }
        }
        let returned = self.function.result.clone();
        let result = returned.as_ref().map(|_| self.add(Expression::CallResult(written)));
        self.function.body.push(Statement::Call { function: written, arguments, result }, Span::UNDEFINED);
        let value = match (result, returned) {
            (Some(value), Some(returned)) if stage == ShaderStage::Vertex => Some(self.with_turned_place(value, returned.ty, returned.binding.as_ref(), Self::turned)),
            (value, _) => value,
        };
        self.function.body.push(Statement::Return { value }, Span::UNDEFINED);
        self.function
    }

    fn add(&mut self, expression: Expression) -> Handle<Expression> {
        self.function.expressions.append(expression, Span::UNDEFINED)
    }

    /// `value` with the place it carries, if any, passed through `turned`.
    fn with_turned_place(&mut self, value: Handle<Expression>, ty: Handle<Type>, binding: Option<&Binding>, turned: Turning<Self>) -> Handle<Expression> {
        let Some(place) = place_in(self.module, ty, binding) else { return value };
        let variable = self.add(Expression::GlobalVariable(self.turn));
        let before = self.function.expressions.len();
        let constants = [0, 1].map(|index| {
            let pointer = self.add(Expression::AccessIndex { base: variable, index });
            self.add(Expression::Load { pointer })
        });
        let result = match place {
            Place::Whole => turned(self, value, constants),
            Place::Member(place) => {
                let TypeInner::Struct { members, .. } = &self.module.types[ty].inner else { unreachable!("a member is of a structure") };
                let mut components: Vec<_> = (0..members.len() as u32).map(|index| self.add(Expression::AccessIndex { base: value, index })).collect();
                components[place as usize] = turned(self, components[place as usize], constants);
                self.add(Expression::Compose { ty, components })
            }
        };
        let emitted = self.function.expressions.range_from(before);
        self.function.body.push(Statement::Emit(emitted), Span::UNDEFINED);
        result
    }

    fn swizzle(&mut self, vector: Handle<Expression>, pattern: [SwizzleComponent; 2]) -> Handle<Expression> {
        self.add(Expression::Swizzle { size: VectorSize::Bi, vector, pattern: [pattern[0], pattern[1], SwizzleComponent::X, SwizzleComponent::X] })
    }

    fn binary(&mut self, op: BinaryOperator, left: Handle<Expression>, right: Handle<Expression>) -> Handle<Expression> {
        self.add(Expression::Binary { op, left, right })
    }

    /// `place` with its x and y through the matrix, and the rest as it is.
    fn through(&mut self, place: Handle<Expression>, matrix: Handle<Expression>, offset: Option<Handle<Expression>>) -> Handle<Expression> {
        use SwizzleComponent::{W, X, Y, Z};
        let [first, second, rest] = [(matrix, [X, Y]), (matrix, [Z, W]), (place, [Z, W])].map(|(vector, pattern)| self.swizzle(vector, pattern));
        let [x, y] = [0, 1].map(|index| self.add(Expression::AccessIndex { base: place, index }));
        let along = self.binary(BinaryOperator::Multiply, first, x);
        let across = self.binary(BinaryOperator::Multiply, second, y);
        let mut plane = self.binary(BinaryOperator::Add, along, across);
        if let Some(offset) = offset {
            let offset = self.swizzle(offset, [X, Y]);
            plane = self.binary(BinaryOperator::Add, plane, offset);
        }
        self.add(Expression::Compose { ty: self.vector, components: vec![plane, rest] })
    }

    fn turned(&mut self, place: Handle<Expression>, [matrix, _]: [Handle<Expression>; 2]) -> Handle<Expression> {
        self.through(place, matrix, None)
    }

    fn back(&mut self, place: Handle<Expression>, [matrix, offset]: [Handle<Expression>; 2]) -> Handle<Expression> {
        self.through(place, matrix, Some(offset))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn through([a, b, c, d, dx, dy, ..]: [f32; 8], (x, y): (f32, f32), offset: f32) -> (f32, f32) {
        (a * x + c * y + dx * offset, b * x + d * y + dy * offset)
    }

    #[test]
    fn a_pixel_turned_back_is_the_one_its_place_was_turned_from() {
        // A picture 100 wide and 40 high, upright.
        let upright = (100.0, 40.0);
        for turn in [Turn::None, Turn::Quarter, Turn::Half, Turn::ThreeQuarters] {
            let (width, height) = turn.size((100, 40));
            let constants = turn.constants((width, height));
            for ndc in [(-1.0, 1.0), (0.5, -0.25), (1.0, -1.0)] {
                let pixel = |(x, y): (f32, f32), (width, height): (f32, f32)| ((x + 1.0) / 2.0 * width, (1.0 - y) / 2.0 * height);
                let drawn = pixel(through(constants, ndc, 0.0), (width as f32, height as f32));
                assert_eq!(through(constants, drawn, 1.0), pixel(ndc, upright), "{turn:?} {ndc:?}");
            }
        }
        // Clockwise: the top of the map is at the right of the picture.
        assert_eq!(through(Turn::Quarter.constants((40, 100)), (0.0, 1.0), 0.0), (1.0, 0.0));
    }
}
