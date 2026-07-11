#include <cmath>
#include <cstddef>
#include <numbers>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "bloom_filter/bloom_filter.hpp"

// NOLINTBEGIN

using namespace bloom_filter;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static std::span<const std::byte> asBytes(const std::string& s)
{
    return std::as_bytes(std::span{s});
}

static void addString(BloomFilter& bf, const std::string& s)
{
    bf.add(asBytes(s));
}

static bool containsString(const BloomFilter& bf, const std::string& s)
{
    return bf.contains(asBytes(s));
}

static HashResult hashesForString(const std::string& s)
{
    return BloomFilter::calculateHashes(asBytes(s));
}

// ---------------------------------------------------------------------------
// Construction / Initialization
// ---------------------------------------------------------------------------

TEST(Init, StoresMaxElements)
{
    BloomFilter bf(100, 0.01);
    EXPECT_EQ(bf.getMaxElements(), 100u);
}

TEST(Init, StoresFalsePositiveRate)
{
    BloomFilter bf(100, 0.01);
    EXPECT_DOUBLE_EQ(bf.getFalsePositiveRate(), 0.01);
}

TEST(Init, BitArrayStartsAllZeros)
{
    BloomFilter bf(100, 0.01);
    const auto& bits = bf.getBitArray();
    size_t setBits = 0;
    for (size_t i = 0; i < bf.getBitArraySize(); ++i)
    {
        if (bits.test(i))
        {
            ++setBits;
        }
    }
    EXPECT_EQ(setBits, 0u);
}

TEST(Init, BitArraySizeIs64BitAligned)
{
    for (size_t n : {1, 7, 50, 999, 10000})
    {
        BloomFilter bf(n, 0.05);
        EXPECT_EQ(bf.getBitArraySize() % BIT_ALIGNMENT, 0u) << "n=" << n;
    }
}

TEST(Init, HashCountIsPositive)
{
    BloomFilter bf(100, 0.01);
    EXPECT_GE(bf.getHashCount(), 1u);
}

TEST(Init, LargerCapacityProducesLargerBitArray)
{
    BloomFilter small(100, 0.01);
    BloomFilter large(10000, 0.01);
    EXPECT_GT(large.getBitArraySize(), small.getBitArraySize());
}

TEST(Init, LowerFpRateProducesLargerBitArray)
{
    BloomFilter relaxed(1000, 0.1);
    BloomFilter strict(1000, 0.001);
    EXPECT_GT(strict.getBitArraySize(), relaxed.getBitArraySize());
}

TEST(Init, SingleElementCapacity)
{
    BloomFilter bf(1, 0.01);
    EXPECT_GE(bf.getBitArraySize(), 1u);
    EXPECT_GE(bf.getHashCount(), 1u);
}

// ---------------------------------------------------------------------------
// Static helper methods
// ---------------------------------------------------------------------------

TEST(CalculateBitSize, KnownFormula)
{
    size_t n = 1000;
    double p = 0.01;
    auto expected = static_cast<size_t>(
        std::ceil(-(static_cast<double>(n) * std::log(p)) / std::pow(std::numbers::ln2, 2.0)));
    EXPECT_EQ(BloomFilter::calculateBitSize(n, p), expected);
}

TEST(CalculateBitSize, ReturnsPositiveForValidInputs)
{
    EXPECT_GT(BloomFilter::calculateBitSize(10, 0.5), 0u);
}

TEST(CalculateBitSize, FpRateNearOneReturnsSmallSize)
{
    size_t m = BloomFilter::calculateBitSize(100, 0.99);
    EXPECT_GE(m, 1u);
}

TEST(CalculateBitSize, VerySmallFpRate)
{
    size_t m = BloomFilter::calculateBitSize(100, 1e-10);
    EXPECT_GT(m, BloomFilter::calculateBitSize(100, 0.01));
}

TEST(CalculateHashCount, KnownFormula)
{
    size_t n = 1000;
    size_t m = 9586;
    auto expected =
        static_cast<size_t>(std::ceil((static_cast<double>(m) / n) * std::numbers::ln2));
    EXPECT_EQ(BloomFilter::calculateHashCount(n, m), expected);
}

TEST(CalculateHashCount, ReturnsAtLeastOne)
{
    EXPECT_GE(BloomFilter::calculateHashCount(1000, 10), 1u);
}

// ---------------------------------------------------------------------------
// add() and contains() — core behavior
// ---------------------------------------------------------------------------

TEST(AddAndContains, ContainsReturnsFalseOnEmptyFilter)
{
    BloomFilter bf(100, 0.01);
    EXPECT_FALSE(containsString(bf, "anything"));
}

TEST(AddAndContains, AddedItemIsFound)
{
    BloomFilter bf(100, 0.01);
    addString(bf, "hello");
    EXPECT_TRUE(containsString(bf, "hello"));
}

TEST(AddAndContains, MultipleItemsAllFound)
{
    BloomFilter bf(1000, 0.01);
    std::vector<std::string> items;
    items.reserve(100);
    for (int i = 0; i < 100; ++i)
    {
        items.push_back("item-" + std::to_string(i));
    }
    for (const auto& item : items)
    {
        addString(bf, item);
    }
    for (const auto& item : items)
    {
        EXPECT_TRUE(containsString(bf, item)) << item << " not found";
    }
}

TEST(AddAndContains, UnaddedItemNotFound)
{
    BloomFilter bf(100, 0.01);
    addString(bf, "present");
    EXPECT_FALSE(containsString(bf, "absent"));
}

TEST(AddAndContains, AddingSameItemTwiceIsIdempotent)
{
    BloomFilter bf(100, 0.01);
    addString(bf, "dup");
    // Store the state after first add by checking which bits are set
    std::vector<bool> bitsAfterFirst(bf.getBitArraySize());
    for (size_t i = 0; i < bf.getBitArraySize(); ++i)
    {
        bitsAfterFirst.at(i) = bf.getBitArray().test(i);
    }
    addString(bf, "dup");
    // Verify the bits haven't changed
    for (size_t i = 0; i < bf.getBitArraySize(); ++i)
    {
        EXPECT_EQ(bf.getBitArray().test(i), bitsAfterFirst.at(i));
    }
}

TEST(AddAndContains, AddSetsBitsInArray)
{
    BloomFilter bf(100, 0.01);
    addString(bf, "test");
    const auto& bits = bf.getBitArray();
    size_t setBits = 0;
    for (size_t i = 0; i < bf.getBitArraySize(); ++i)
    {
        if (bits.test(i))
        {
            ++setBits;
        }
    }
    EXPECT_GE(setBits, 1u);
}

// ---------------------------------------------------------------------------
// Edge-case inputs to add / contains
// ---------------------------------------------------------------------------

TEST(EdgeCaseInputs, EmptyString)
{
    BloomFilter bf(100, 0.01);
    addString(bf, "");
    EXPECT_TRUE(containsString(bf, ""));
    EXPECT_FALSE(containsString(bf, "notempty"));
}

TEST(EdgeCaseInputs, VeryLongString)
{
    BloomFilter bf(100, 0.01);
    std::string longStr(100000, 'a');
    addString(bf, longStr);
    EXPECT_TRUE(containsString(bf, longStr));
}

TEST(EdgeCaseInputs, UnicodeStrings)
{
    BloomFilter bf(100, 0.01);
    std::string s = "caf\xc3\xa9"; // "café" in UTF-8
    addString(bf, s);
    EXPECT_TRUE(containsString(bf, s));
}

TEST(EdgeCaseInputs, Emoji)
{
    BloomFilter bf(100, 0.01);
    std::string s = "\xf0\x9f\x98\x80\xf0\x9f\x9a\x80"; // 😀🚀 in UTF-8
    addString(bf, s);
    EXPECT_TRUE(containsString(bf, s));
}

TEST(EdgeCaseInputs, SpecialCharacters)
{
    BloomFilter bf(100, 0.01);
    std::string specials = "!@#$%^&*()_+-=[]{}|;':\",./<>?\\\n\t";
    specials += '\0'; // include null byte
    addString(bf, specials);
    EXPECT_TRUE(containsString(bf, specials));
}

TEST(EdgeCaseInputs, WhitespaceOnly)
{
    BloomFilter bf(100, 0.01);
    addString(bf, "   ");
    EXPECT_TRUE(containsString(bf, "   "));
    EXPECT_FALSE(containsString(bf, "  "));
}

TEST(EdgeCaseInputs, SimilarStringsDistinguished)
{
    BloomFilter bf(1000, 0.001);
    addString(bf, "abc");
    EXPECT_TRUE(containsString(bf, "abc"));
    EXPECT_FALSE(containsString(bf, "abd"));
    EXPECT_FALSE(containsString(bf, "ab"));
    EXPECT_FALSE(containsString(bf, "abcd"));
}

// ---------------------------------------------------------------------------
// False positive rate — statistical validation
// ---------------------------------------------------------------------------

TEST(FalsePositiveRate, EmpiricalFpRateWithinTolerance)
{
    size_t n = 10000;
    double targetFp = 0.05;
    BloomFilter bf(n, targetFp);

    for (size_t i = 0; i < n; ++i)
    {
        addString(bf, "member-" + std::to_string(i));
    }

    size_t trials = 50000;
    size_t falsePositives = 0;
    for (size_t i = 0; i < trials; ++i)
    {
        if (containsString(bf, "nonmember-" + std::to_string(i)))
        {
            falsePositives++;
        }
    }
    double observedFp = static_cast<double>(falsePositives) / trials;

    EXPECT_LT(observedFp, targetFp * 2)
        << "Observed FP rate " << observedFp << " exceeds 2x target " << targetFp;
}

TEST(FalsePositiveRate, NoFalseNegatives)
{
    BloomFilter bf(5000, 0.01);
    std::vector<std::string> items;
    items.reserve(5000);
    for (int i = 0; i < 5000; ++i)
    {
        items.push_back("item-" + std::to_string(i));
    }
    for (const auto& item : items)
    {
        addString(bf, item);
    }
    for (const auto& item : items)
    {
        EXPECT_TRUE(containsString(bf, item));
    }
}

// ---------------------------------------------------------------------------
// Combined hash function
// ---------------------------------------------------------------------------

TEST(CombinedHash, HashWithinBounds)
{
    BloomFilter bf(100, 0.01);
    HashResult hashes = hashesForString("test");
    for (size_t i = 1; i <= bf.getHashCount(); ++i)
    {
        size_t h = (hashes.hash1 + (i * hashes.hash2)) % bf.getBitArraySize();
        EXPECT_LT(h, bf.getBitArraySize());
    }
}

TEST(CombinedHash, DifferentIndicesProduceDifferentHashes)
{
    BloomFilter bf(1000, 0.01);
    HashResult hashes = hashesForString("test");
    std::set<size_t> positions;
    for (size_t i = 1; i <= bf.getHashCount(); ++i)
    {
        positions.insert((hashes.hash1 + (i * hashes.hash2)) % bf.getBitArraySize());
    }
    EXPECT_GT(positions.size(), 1u);
}

TEST(CombinedHash, DifferentItemsProduceDifferentHashes)
{
    HashResult h1 = hashesForString("alpha");
    HashResult h2 = hashesForString("beta");
    EXPECT_TRUE(h1.hash1 != h2.hash1 || h1.hash2 != h2.hash2);
}

// ---------------------------------------------------------------------------
// Invalid / boundary constructor arguments
// ---------------------------------------------------------------------------

TEST(InvalidConstructorArgs, ZeroMaxElements)
{
    EXPECT_THROW(BloomFilter(0, 0.01), std::invalid_argument);
}

// Note: test_negative_max_elements is skipped because maxElements is size_t
// (unsigned), so a negative literal wraps to a large positive value.

TEST(InvalidConstructorArgs, FpRateZero)
{
    EXPECT_THROW(BloomFilter(100, 0.0), std::invalid_argument);
}

TEST(InvalidConstructorArgs, FpRateOne)
{
    EXPECT_THROW(BloomFilter(100, 1.0), std::invalid_argument);
}

TEST(InvalidConstructorArgs, FpRateGreaterThanOne)
{
    EXPECT_THROW(BloomFilter(100, 1.5), std::invalid_argument);
}

TEST(InvalidConstructorArgs, FpRateNegative)
{
    EXPECT_THROW(BloomFilter(100, -0.01), std::invalid_argument);
}

// NOLINTEND
