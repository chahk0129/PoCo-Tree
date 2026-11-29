#pragma once
#include <cmath>
#include "util/options.h"
#include "util/cxxopts.hpp"

class Parser {
public:
    static options_t parse(int argc, char* argv[]) {
        options_t opt;
        cxxopts::Options options("Index-Benchmark", "Benchmark framework for disk-based index structures");
        options.add_options()
            ("k,keyDistribution", "Key distribution (sequential, random, timestamp)", cxxopts::value<std::string>()->default_value("random"))
            ("i,index", "Index type (pocotree, pocotreecompressed, btree, btreecompressed, pgm, fitingtree, alex, lipp)", cxxopts::value<std::string>()->default_value("pocotree"))
            ("n,num", "Default for both --loadNum and --runNum", cxxopts::value<size_t>()->default_value("1000000"))
            ("loadNum", "Number of keys read for the load phase (default: --num). With --input and --insert > 0, ceil(insert * runNum) of them are held back from the load and used as the insert ops' new keys", cxxopts::value<size_t>()->default_value("0"))
            ("runNum", "Number of operations in the operations phase (default: --num)", cxxopts::value<size_t>()->default_value("0"))
            ("insert", "Mixed workload insert ratio (test/run.cpp)", cxxopts::value<double>()->default_value("0.0"))
            ("update", "Mixed workload update ratio (test/run.cpp)", cxxopts::value<double>()->default_value("0.0"))
            ("lookup", "Mixed workload lookup ratio (test/run.cpp)", cxxopts::value<double>()->default_value("1.0"))
            ("scan", "Mixed workload scan ratio (test/run.cpp)", cxxopts::value<double>()->default_value("0.0"))
            ("delete", "Mixed workload delete ratio (test/run.cpp)", cxxopts::value<double>()->default_value("0.0"))
            ("r,scanRange", "Number of entries requested per scan op", cxxopts::value<size_t>()->default_value("100"))
            ("scanRatio2", "Mixed workload second scan ratio, independent of --scan (test/run.cpp)", cxxopts::value<double>()->default_value("0.0"))
            ("scanRange2", "Number of entries requested per --scanRatio2 scan op", cxxopts::value<size_t>()->default_value("1000"))
            ("loadOnly", "Run the load phase only, skip runOperations", cxxopts::value<bool>()->default_value("false")->implicit_value("true"))
            ("fillFactor", "Target fill factor for bulk load", cxxopts::value<double>()->default_value("1.0"))
            ("insertLoad", "Load via a per-key insert() loop instead of bulkLoad()", cxxopts::value<bool>()->default_value("false")->implicit_value("true"))
            ("output", "Directory to write the index's .db file into (e.g. an HDD/SSD mount point)", cxxopts::value<std::string>()->default_value(""))
            ("input", "Path to an existing SOSD-format binary dataset to load keys from (first `num` keys; default: synthetic generation)", cxxopts::value<std::string>()->default_value(""))
            ("bufferPool", "Enable the bounded-capacity LRU page cache (see system/buffer_pool.h)", cxxopts::value<bool>()->default_value("false")->implicit_value("true"))
            ("bufferPoolPages", "Buffer pool capacity in kPageSize pages (only used when --bufferPool is set)", cxxopts::value<size_t>()->default_value("1024"))
            ("bufferPoolNonLeafOnly", "With --bufferPool: never cache leaf pages, only non-leaf ones (poco_tree only; other indexes ignore it)", cxxopts::value<bool>()->default_value("false")->implicit_value("true"))
            ("phases", "Comma-separated phases run in order on the one loaded index instead of a single operations phase, each type:count with type in {lookup, scan, insert, balanced} (balanced mixes by --insert/--lookup/--scan); a scan entry may set its own range as scan:count@range (default --scanRange), e.g. lookup:1000000,scan:10000@1000,insert:50000000; a cold_ prefix on lookup/scan (cold_lookup:1000000) empties the buffer pool before that phase", cxxopts::value<std::string>()->default_value(""))
            ("appendInserts", "With --input: load the file's first --loadNum keys and use the file's next keys, in order, as the insert keys (every insert is an append)", cxxopts::value<bool>()->default_value("false")->implicit_value("true"))
            ("keyStatsAfter", "With --phases: print per-level node/page/entry counts once, after this 1-based phase (0 = never; pocotree, btree and their compressed variants only)", cxxopts::value<size_t>()->default_value("0"))
            ("h,help", "Print usage");

        auto result = options.parse(argc, argv);
        if (result.count("help")) {
            std::cout << options.help() << std::endl;
            exit(0);
        }

        if (result.count("keyDistribution")) opt.keyDist = keyDistributionFromString(result["keyDistribution"].as<std::string>());
        if (result.count("index"))           opt.indexType = indexTypeFromString(result["index"].as<std::string>());
        if (result.count("num"))             opt.numOps = result["num"].as<size_t>();
        opt.loadNum = result["loadNum"].as<size_t>();
        opt.runNum  = result["runNum"].as<size_t>();
        if (opt.loadNum == 0) opt.loadNum = opt.numOps;
        if (opt.runNum == 0)  opt.runNum = opt.numOps;
        opt.insertRatio = result["insert"].as<double>();
        opt.updateRatio = result["update"].as<double>();
        opt.lookupRatio = result["lookup"].as<double>();
        opt.scanRatio   = result["scan"].as<double>();
        opt.deleteRatio = result["delete"].as<double>();
        opt.scanRange   = result["scanRange"].as<size_t>();
        opt.scanRatio2 = result["scanRatio2"].as<double>();
        opt.scanRange2 = result["scanRange2"].as<size_t>();
        opt.loadOnly    = result["loadOnly"].as<bool>();
        opt.fillFactor  = result["fillFactor"].as<double>();
        opt.insertLoad  = result["insertLoad"].as<bool>();
        opt.output      = result["output"].as<std::string>();
        opt.input       = result["input"].as<std::string>();
        opt.bufferPool      = result["bufferPool"].as<bool>();
        opt.bufferPoolPages = result["bufferPoolPages"].as<size_t>();
        opt.bufferPoolNonLeafOnly = result["bufferPoolNonLeafOnly"].as<bool>();
        opt.appendInserts   = result["appendInserts"].as<bool>();
        opt.keyStatsAfter   = result["keyStatsAfter"].as<size_t>();
        opt.phases          = parsePhases(result["phases"].as<std::string>());

        bool hasBalanced = false;
        for (const auto& phase : opt.phases)
            hasBalanced |= (phase.type == PhaseType::BALANCED);
        if (hasBalanced && (opt.updateRatio > 0.0 || opt.scanRatio2 > 0.0 || opt.deleteRatio > 0.0)) {
            std::cerr << "Error: a balanced phase only mixes --insert/--lookup/--scan;"
                       << " --update/--scanRatio2/--delete must be 0" << std::endl;
            exit(1);
        }
        if (opt.appendInserts && opt.input.empty()) {
            std::cerr << "Error: --appendInserts requires --input" << std::endl;
            exit(1);
        }

        double ratioSum = opt.insertRatio + opt.updateRatio + opt.lookupRatio + opt.scanRatio
                         + opt.scanRatio2 + opt.deleteRatio;
        if (std::abs(ratioSum - 1.0) > 1e-6) {
            std::cerr << "Error: --insert + --update + --lookup + --scan + --scanRatio2 + --delete"
                       << " must sum to 1.0 (got " << ratioSum << ")" << std::endl;
            exit(1);
        }

        return opt;
    }

private:
    // "lookup:1000000,cold_scan:10000@1000" -> {{LOOKUP, 1000000}, {SCAN, 10000, range 1000, cold}}; exits on a
    // malformed entry.
    static std::vector<Phase> parsePhases(const std::string& spec) {
        std::vector<Phase> phases;
        size_t pos = 0;
        while (pos < spec.size()) {
            size_t end = spec.find(',', pos);
            if (end == std::string::npos) end = spec.size();
            const std::string item = spec.substr(pos, end - pos);
            pos = end + 1;

            const size_t colon = item.find(':');
            if (colon == std::string::npos || colon == 0 || colon + 1 == item.size()) {
                std::cerr << "Error: --phases entry '" << item << "' is not type:count" << std::endl;
                exit(1);
            }
            std::string type = item.substr(0, colon);
            Phase phase;
            if (type.rfind("cold_", 0) == 0) {
                phase.cold = true;
                type = type.substr(5);
                if (type != "lookup" && type != "scan") {
                    std::cerr << "Error: --phases entry '" << item << "': only lookup/scan phases can be cold_" << std::endl;
                    exit(1);
                }
            }
            if (type == "lookup") phase.type = PhaseType::LOOKUP;
            else if (type == "scan") phase.type = PhaseType::SCAN;
            else if (type == "insert") phase.type = PhaseType::INSERT;
            else if (type == "balanced") phase.type = PhaseType::BALANCED;
            else {
                std::cerr << "Error: unknown --phases type '" << type << "'" << std::endl;
                exit(1);
            }
            std::string count = item.substr(colon + 1);
            const size_t at = count.find('@');
            if (at != std::string::npos) {
                if (phase.type != PhaseType::SCAN) {
                    std::cerr << "Error: --phases entry '" << item << "': only scan phases take @<range>" << std::endl;
                    exit(1);
                }
                try {
                    phase.scanRange = std::stoull(count.substr(at + 1));
                } catch (...) {
                    phase.scanRange = 0;
                }
                if (phase.scanRange == 0) {
                    std::cerr << "Error: --phases entry '" << item << "' has a bad scan range" << std::endl;
                    exit(1);
                }
                count = count.substr(0, at);
            }
            try {
                phase.num = std::stoull(count);
            } catch (...) {
                std::cerr << "Error: --phases entry '" << item << "' has a bad count" << std::endl;
                exit(1);
            }
            phases.push_back(phase);
        }
        return phases;
    }
};