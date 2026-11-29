// Standalone unit test for PocoTreeCompressed::ChildEntryPageCodec, decoupled from the tree it
// will be used inside. Verifies round-trip encode->decode across varied childPages distributions.
// blockIDs/childPagesCum below simulate a page's raw arrays (encode/decode write/read them via
// plain pointers, exactly as internal_node.cpp will point directly into real page memory).
#include "index/poco_tree_compressed/child_entry_codec.h"

#include <cstdio>
#include <random>
#include <vector>

using PocoTreeCompressed::ChildEntry;
using PocoTreeCompressed::ChildEntryPageCodec;

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::printf("FAIL: %s (line %d)\n", msg, __LINE__); ++g_failures; } \
} while (0)

// Build `childPagesPerEntry.size()` entries whose flattened, concatenated keys are strictly
// increasing (the codec's required invariant), each entry getting the given number of its own keys.
std::vector<ChildEntry<Key>> makeEntries(const std::vector<int>& childPagesPerEntry, Key startKey, Key step) {
    std::vector<ChildEntry<Key>> entries;
    Key k = startKey;
    PageID nextBlockID = 1000;
    for (int cp : childPagesPerEntry) {
        ChildEntry<Key> e;
        e.blockID = nextBlockID++;
        e.childPages = cp;
        for (int j = 0; j < cp; ++j) {
            e.keys[j] = k;
            k += step;
        }
        entries.push_back(e);
    }
    return entries;
}

template <typename KeyCodec>
void checkRoundTrip(const char* name, const std::vector<int>& childPagesPerEntry) {
    std::printf("--- %s (entries=%zu) ---\n", name, childPagesPerEntry.size());
    auto entries = makeEntries(childPagesPerEntry, /*startKey=*/10, /*step=*/3);
    const int count = static_cast<int>(entries.size());

    std::vector<PageID> blockIDs(count);
    std::vector<int> keyEndOffsets(count);
    std::vector<std::byte> compressed;
    uint32_t keyCount = 0;
    using Codec = ChildEntryPageCodec<Key, KeyCodec>;
    int rc = Codec::encode(entries.data(), count, blockIDs.data(), keyEndOffsets.data(), compressed, keyCount);
    CHECK(rc == 0, "encode should succeed");

    // Last entry's key-end offset must equal the total flat key count.
    if (count > 0)
        CHECK(keyEndOffsets[count - 1] == static_cast<int>(keyCount), "final key-end offset must equal keyCount");

    std::vector<ChildEntry<Key>> decoded(count);
    rc = Codec::decode(blockIDs.data(), keyEndOffsets.data(), count,
                        compressed.data(), compressed.size(), keyCount, decoded.data());
    CHECK(rc == 0, "decode should succeed");

    for (int i = 0; i < count; ++i) {
        CHECK(decoded[i].blockID == entries[i].blockID, "blockID must round-trip exactly");
        CHECK(decoded[i].childPages == entries[i].childPages, "childPages must round-trip exactly");
        for (int j = 0; j < entries[i].childPages; ++j)
            CHECK(decoded[i].keys[j] == entries[i].keys[j], "each fence key must round-trip exactly");
    }
}

// Runs every case against one key codec -- ChildEntryPageCodec is templated on it, and each
// codec has its own encodeFrom/decodeTo implementation behind the shared gather/scatter views.
template <typename KeyCodec>
void runAll() {
    checkRoundTrip<KeyCodec>("empty page", {});
    checkRoundTrip<KeyCodec>("single entry, single key", {1});
    checkRoundTrip<KeyCodec>("single entry, full kMaxPages keys", {static_cast<int>(kMaxPages)});
    checkRoundTrip<KeyCodec>("many entries, all childPages=1", std::vector<int>(50, 1));
    checkRoundTrip<KeyCodec>("many entries, all childPages=kMaxPages", std::vector<int>(4, static_cast<int>(kMaxPages)));
    checkRoundTrip<KeyCodec>("mixed childPages", {1, 3, 1, static_cast<int>(kMaxPages), 2, 1, 10});

    // Larger, more realistic page.
    {
        std::vector<int> mixed;
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> dist(1, static_cast<int>(kMaxPages));
        for (int i = 0; i < 200; ++i)
            mixed.push_back(dist(rng));
        checkRoundTrip<KeyCodec>("large randomized page", mixed);
    }

}

int main() {
    std::printf("===== DeltaOfDeltaRLECodec =====\n");
    runAll<Compression::DeltaOfDeltaRLECodec<Key>>();
    std::printf("===== FrameOfReferenceCodec =====\n");
    runAll<Compression::FrameOfReferenceCodec<Key>>();

    if (g_failures == 0)
        std::printf("\nALL CHECKS PASSED\n");
    else
        std::printf("\n%d CHECK(S) FAILED\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
