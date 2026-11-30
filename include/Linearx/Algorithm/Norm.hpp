/**
 * @file Norm.hpp
 * @brief Aggregate header for the implemented Linearx norm algorithms.
 *
 * SVD-dependent and specialized norm headers remain empty roadmap files:
 * `Spectral.hpp`, `Nuclear.hpp`, `Schatten.hpp`, `KyFan.hpp`, `CP.hpp`, and
 * `Pseudo.hpp`. They are intentionally not included here until implemented.
 */

#pragma once

#include <Linearx/Algorithm/Norm/Consistent.hpp>
#include <Linearx/Algorithm/Norm/Dual.hpp>
#include <Linearx/Algorithm/Norm/EntryL1.hpp>
#include <Linearx/Algorithm/Norm/EntryMax.hpp>
#include <Linearx/Algorithm/Norm/Entrywise.hpp>
#include <Linearx/Algorithm/Norm/Euclidean.hpp>
#include <Linearx/Algorithm/Norm/Frobenius.hpp>
#include <Linearx/Algorithm/Norm/Induced.hpp>
#include <Linearx/Algorithm/Norm/Infinity.hpp>
#include <Linearx/Algorithm/Norm/Manhattan.hpp>
#include <Linearx/Algorithm/Norm/Maxcol.hpp>
#include <Linearx/Algorithm/Norm/Maxrow.hpp>
#include <Linearx/Algorithm/Norm/Minkowski.hpp>
#include <Linearx/Algorithm/Norm/Quadratic.hpp>
#include <Linearx/Algorithm/Norm/Weighted.hpp>