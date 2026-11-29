#include "benchmark/benchmark.h"
#include "util/parser.h"

int main(int argc, char* argv[]) {
    auto options = Parser::parse(argc, argv);
    kLoadFactor = options.fillFactor;
    if (!options.output.empty())
        kDataFile = options.output + "/data.db";
    Benchmark<Key, Value> bench(options.indexType, options.bufferPool, options.bufferPoolPages);
    g_bufferPool->setCacheLeaves(!options.bufferPoolNonLeafOnly);
    // With a dataset, hold back one key per operations-phase insert so those inserts have real,
    // not-yet-loaded dataset keys to use (only meaningful when a run phase exists at all).
    size_t insertReserve = 0;
    if (!options.phases.empty()) {
        for (const auto& phase : options.phases)
            insertReserve += phaseInsertCount(phase, options);
    }
    else if (!options.loadOnly)
        insertReserve = static_cast<size_t>(std::ceil(options.insertRatio * options.runNum));
    // appendInserts: loadNum keys get loaded and the reserve is read on top of them (the file's next
    // keys), rather than carved out of the loadNum read.
    const size_t numRead = options.appendInserts ? options.loadNum + insertReserve : options.loadNum;
    bench.runLoad(options.keyDist, numRead, options.insertLoad, options.input, insertReserve, options.appendInserts);
    if (!options.phases.empty())
        bench.runPhases(options);
    else if (!options.loadOnly)
        bench.runOperations(options.runNum, options);
    return 0;
}
