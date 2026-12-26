#pragma once

#include <string>
#include <vector>

namespace fluxgs {

// Runs the `fluxgs pipeline` subcommand (video or images -> scene.ply + scene.json).
// If `out_train_argv` is populated and the return value is 0, main() continues directly
// into the existing training path with those arguments (zero code duplication).
// If `skip_train` was requested (or an error occurred), `out_train_argv` stays empty.
int run_pipeline_command(int argc, char** argv, std::vector<std::string>& out_train_argv);

} // namespace fluxgs
