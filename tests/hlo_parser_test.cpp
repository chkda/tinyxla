#include "tinyxla/hlo_parser.h"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "tinyxla/hlo_verifier.h"

namespace tinyxla {
namespace {

TEST(HloParserTest, ParsesAndRoundTripsLinearRelu) {
    const std::string hlo =
        "HloModule linear_relu\n\n"
        "ENTRY main {\n"
        "  %x = f32[4,8] parameter(0)\n"
        "  %w = f32[8,16] parameter(1)\n"
        "  %mm = f32[4,16] dot(%x,%w)\n"
        "  %b = f32[16] parameter(2)\n"
        "  %bcast = f32[4,16] broadcast(%b), dimensions={1}\n"
        "  %bias = f32[4,16] add(%mm,%bcast)\n"
        "  %zero = f32[] constant(0)\n"
        "  %zeros = f32[4,16] broadcast(%zero), dimensions={}\n"
        "  ROOT %out = f32[4,16] max(%bias,%zeros)\n"
        "}";

    auto mod = parse_hlo_module(hlo);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(mod->name(), "linear_relu");
    EXPECT_EQ(mod->to_string(), hlo);

    VerificationResult res = verify_module(*mod);
    EXPECT_TRUE(res.ok()) << res.summary();
}

TEST(HloParserTest, ParsesAllOpsConstantsCommentsAndMultipleComputations) {
    const std::string hlo = R"(
        // Full opset smoke test
        HloModule all_ops

        helper {
          %a = f32[2,3] parameter(0)
          %t = f32[3,2] transpose(%a), dimensions={1,0}
          %r = f32[6] reshape(%t)
          ROOT %n = f32[6] neg(%r)
        }

        ENTRY main {
          %x = f32[2,3] parameter(0)
          %c = f32[2,3] constant({-1.5,0,2.5,3,4,5})
          %s = f32[2,3] sub(%x, %c)
          %m = f32[2,3] mul(%s, %x)
          %d = f32[2,3] div(%m, %c)
          %e = f32[2,3] exp(%d)
          %rmax = f32[2] reduce(%e), dimensions={1}, kind=max
          ROOT %total = f32[] reduce(%rmax), dimensions={0}, kind=sum
        }
    )";

    auto mod = parse_hlo_module(hlo);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(mod->computation_count(), 2);
    ASSERT_NE(mod->find_computation("helper"), nullptr);
    ASSERT_NE(mod->entry_computation(), nullptr);

    // Round-trip stability: parsing printed IR yields identical text.
    std::string printed = mod->to_string();
    auto reparsed = parse_hlo_module(printed);
    EXPECT_EQ(reparsed->to_string(), printed);

    VerificationResult res = verify_module(*mod);
    EXPECT_TRUE(res.ok()) << res.summary();
}

TEST(HloParserTest, ParseIsSeparateFromVerification) {
    // Semantically invalid dot (inner dims 8 != 5), but syntactically valid TinyHLO.
    const std::string bad_shapes = R"(
        HloModule bad_dot
        ENTRY main {
          %x = f32[4,8] parameter(0)
          %w = f32[5,16] parameter(1)
          ROOT %mm = f32[4,16] dot(%x,%w)
        }
    )";

    auto mod = parse_hlo_module(bad_shapes);
    ASSERT_NE(mod, nullptr);
    EXPECT_FALSE(verify_module(*mod).ok());
}

TEST(HloParserTest, RejectsSyntaxAndUndefinedOperandErrors) {
    EXPECT_THROW(parse_hlo_module("NotAModule foo"), std::invalid_argument);
    EXPECT_THROW(parse_hlo_module("HloModule m ENTRY main { %x = f32[4] badop() }"),
                 std::invalid_argument);
    EXPECT_THROW(parse_hlo_module("HloModule m ENTRY main { %y = f32[4] neg(%missing) }"),
                 std::invalid_argument);
    EXPECT_THROW(parse_hlo_module("HloModule m ENTRY main { %x = f32[4] parameter(0)"),
                 std::invalid_argument);
}

}  // namespace
}  // namespace tinyxla
