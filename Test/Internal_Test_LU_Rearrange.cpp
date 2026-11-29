#include <Linearx/Algorithm/LU.hpp>

#include <iostream>

int main( ) {
    using Vector = linearx::Vector<std::size_t, 0>;

    Vector displacement = Vector::From(3, {2, 0, 1});
    Vector forward = Vector::From(3, {10, 20, 30});
    Vector inverse = forward;

    const linearx::VectorView displacementView = displacement;
    const linearx::VectorView forwardView = forward;
    const linearx::VectorView inverseView = inverse;

    linearx::Internal_Forward_Rearrange_From_Displacement(displacementView, forwardView);
    linearx::Internal_Backward_Rearrange_From_Displacement(displacementView, inverseView);

    const bool forwardOk = forward[0] == 30 && forward[1] == 10 && forward[2] == 20;
    const bool inverseOk = inverse[0] == 20 && inverse[1] == 30 && inverse[2] == 10;

    Vector roundTrip = Vector::From(3, {10, 20, 30});
    const linearx::VectorView roundTripView = roundTrip;
    linearx::Internal_Forward_Rearrange_From_Displacement(displacementView, roundTripView);
    linearx::Internal_Backward_Rearrange_From_Displacement(displacementView, roundTripView);
    const bool roundTripOk = roundTrip[0] == 10 && roundTrip[1] == 20 && roundTrip[2] == 30;

    std::cout << "rearrange checks: "
              << (forwardOk ? "forward " : "forward FAILED ")
              << (inverseOk ? "inverse " : "inverse FAILED ")
              << (roundTripOk ? "round-trip" : "round-trip FAILED")
              << '\n';
    return forwardOk && inverseOk && roundTripOk ? 0 : 1;
}
