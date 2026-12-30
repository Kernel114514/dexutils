//! Schubfach binary-to-decimal formatting matching Java's `Float.toString` and
//! `Double.toString` rules for IEEE 754 binary32 and binary64 values.

/// Formats IEEE 754 binary32 bits matching Java's `Float.toString(v)` (without trailing `'f'`).
pub fn format_java_float(bits: u32) -> String {
    const Q_MIN: i32 = -149;
    const C_MIN: u64 = 1 << 23;
    const EXP_MASK: u32 = 0xff;
    const MANT_MASK: u32 = (1 << 23) - 1;

    let neg = (bits >> 31) != 0;
    let biased_exp = (bits >> 23) & EXP_MASK;
    let mant = bits & MANT_MASK;

    if biased_exp == EXP_MASK {
        return if mant != 0 {
            String::from("NaN")
        } else if neg {
            String::from("-Infinity")
        } else {
            String::from("Infinity")
        };
    }

    let (c, q) = if biased_exp == 0 {
        if mant == 0 {
            return String::from(if neg { "-0.0" } else { "0.0" });
        }
        (u64::from(mant), Q_MIN)
    } else {
        (C_MIN | u64::from(mant), (biased_exp as i32) - 150)
    };

    let (digits, exp10) = to_decimal(c, q, C_MIN, Q_MIN);
    format_decimal(neg, digits, exp10)
}

/// Formats IEEE 754 binary64 bits matching Java's `Double.toString(v)`.
pub fn format_java_double(bits: u64) -> String {
    const Q_MIN: i32 = -1074;
    const C_MIN: u64 = 1 << 52;
    const EXP_MASK: u64 = 0x7ff;
    const MANT_MASK: u64 = (1 << 52) - 1;

    let neg = (bits >> 63) != 0;
    let biased_exp = (bits >> 52) & EXP_MASK;
    let mant = bits & MANT_MASK;

    if biased_exp == EXP_MASK {
        return if mant != 0 {
            String::from("NaN")
        } else if neg {
            String::from("-Infinity")
        } else {
            String::from("Infinity")
        };
    }

    let (c, q) = if biased_exp == 0 {
        if mant == 0 {
            return String::from(if neg { "-0.0" } else { "0.0" });
        }
        (mant, Q_MIN)
    } else {
        (C_MIN | mant, (biased_exp as i32) - 1075)
    };

    let (digits, exp10) = to_decimal(c, q, C_MIN, Q_MIN);
    format_decimal(neg, digits, exp10)
}

/// Minimum decimal exponent `e = -k` stored in [`POW10_G`].
const G_MIN_EXP: i32 = -292;

/// Exact `floor(e * log10(2))` for `e` in `[-1500, 1500]`.
#[inline]
const fn floor_log10_pow2(e: i32) -> i32 {
    (e * 1_262_611) >> 22
}

/// Exact `floor(e * log10(2) - log10(4/3))` for `e` in `[-1500, 1500]`.
#[inline]
const fn floor_log10_three_quarters_pow2(e: i32) -> i32 {
    (e * 1_262_611 - 524_031) >> 22
}

/// Exact `floor(e * log2(10))` for `e` in `[-400, 400]`.
#[inline]
const fn floor_log2_pow10(e: i32) -> i32 {
    (e * 1_741_647) >> 19
}

/// Computes `floor(y) | sticky` for `y = cp * 2^q * 10^e`, where `e = -k`,
/// `f = floor_log2_pow10(e)`, `shift = (q + f) as u32` (in `0..=3`), and
/// `g = ceil(10^e * 2^(127 - f))`.
///
/// For all IEEE 754 binary32/binary64 operands (`cp < 2^55`, `shift <= 3`),
/// `a = cp << shift < 2^58`, so the upward rounding error from `g` is strictly
/// less than `a / 2^127 < 2^-69`. Every non-integer `cp * 2^q * 10^e` in the
/// binary32/binary64 exponent range stays at least `2^-66` away from any
/// integer, making both the floor and the sticky bit exact.
#[inline]
fn scale_sticky(cp: u64, shift: u32, g: u128) -> u64 {
    debug_assert!(shift <= 3);
    let a = cp << shift;
    let g_hi = (g >> 64) as u64;
    let g_lo = g as u64;
    let p_lo = u128::from(a) * u128::from(g_lo);
    let p_hi = u128::from(a) * u128::from(g_hi);
    // p_hi < 2^122 and p_lo >> 64 < 2^58, so this sum cannot overflow u128.
    let sum = p_hi + (p_lo >> 64);
    let int_part = (sum >> 63) as u64;
    let frac_hi = sum & ((1u128 << 63) - 1);
    let is_inexact = frac_hi != 0 || (p_lo as u64) >= a;
    int_part | u64::from(is_inexact)
}

/// Converts a positive finite value `c * 2^q` into `(significand, exp10)` such
/// that `significand * 10^exp10` matches Java's Schubfach output.
fn to_decimal(c: u64, q: i32, c_min: u64, q_min: i32) -> (u64, i32) {
    let irregular = c == c_min && q > q_min;
    let cb = c << 2;
    let cbl = cb - if irregular { 1 } else { 2 };
    let cbr = cb + 2;

    let k = if irregular {
        floor_log10_three_quarters_pow2(q)
    } else {
        floor_log10_pow2(q)
    };
    let e = -k;
    let f = floor_log2_pow10(e);
    let shift = (q + f) as u32;
    let g = POW10_G[(e - G_MIN_EXP) as usize];

    let vb_init = scale_sticky(cb, shift, g);
    let (vbl, vb, vbr, k_out) = if (vb_init >> 2) < 10 {
        // Smallest subnormals (e.g. f32 1..=7, f64 1..=2) fall below 10 at scale 10^k;
        // scale operands by 10 to match Java's minimum two-digit Schubfach output
        // (e.g. 1.4E-45, 4.9E-324) without requiring an extra table entry.
        (
            scale_sticky(cbl * 10, shift, g),
            scale_sticky(cb * 10, shift, g),
            scale_sticky(cbr * 10, shift, g),
            k - 1,
        )
    } else {
        (
            scale_sticky(cbl, shift, g),
            vb_init,
            scale_sticky(cbr, shift, g),
            k,
        )
    };

    // Round-to-even interval boundary: closed (out = 0) when c is even, open (out = 1) when odd.
    let out = c & 1;
    let s = vb >> 2;
    let vb_lo = vbl + out;
    let vb_hi = vbr - out;

    if s >= 100 {
        let sp10 = 10 * (s / 10);
        let tp10 = sp10 + 10;
        let up_in = vb_lo <= (sp10 << 2);
        let wp_in = (tp10 << 2) <= vb_hi;
        if up_in != wp_in {
            return (if up_in { sp10 } else { tp10 }, k_out);
        }
        if up_in && wp_in {
            let mid = (sp10 << 2) + 20;
            let pick_down = vb < mid || (vb == mid && (s / 10).is_multiple_of(2));
            return (if pick_down { sp10 } else { tp10 }, k_out);
        }
    }

    let dn = vb_lo <= (s << 2);
    let up = ((s + 1) << 2) <= vb_hi;
    if dn != up {
        return (if dn { s } else { s + 1 }, k_out);
    }
    let mid = (s << 2) + 2;
    let pick_down = vb < mid || (vb == mid && s.is_multiple_of(2));
    (if pick_down { s } else { s + 1 }, k_out)
}

/// Formats a positive decimal value `significand * 10^exp10` using Java's rules:
/// plain notation for `10^-3 <= |v| < 10^7`, scientific notation otherwise,
/// always with a decimal point and at least one fractional digit.
fn format_decimal(neg: bool, mut significand: u64, mut exp10: i32) -> String {
    while significand.is_multiple_of(10) {
        significand /= 10;
        exp10 += 1;
    }

    // At most 17 digits for binary64 (9 for binary32).
    let mut rev = [0u8; 20];
    let mut len = 0usize;
    let mut n = significand;
    while n > 0 {
        rev[len] = b'0' + (n % 10) as u8;
        n /= 10;
        len += 1;
    }

    let mut digits = [0u8; 20];
    for i in 0..len {
        digits[i] = rev[len - 1 - i];
    }

    let sci_exp = exp10 + (len as i32) - 1;
    let mut out = String::with_capacity(28);
    if neg {
        out.push('-');
    }

    if (0..=6).contains(&sci_exp) {
        let int_digits = (sci_exp + 1) as usize;
        if int_digits >= len {
            for &b in &digits[..len] {
                out.push(b as char);
            }
            for _ in len..int_digits {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            for &b in &digits[..int_digits] {
                out.push(b as char);
            }
            out.push('.');
            for &b in &digits[int_digits..len] {
                out.push(b as char);
            }
        }
    } else if (-3..0).contains(&sci_exp) {
        out.push_str("0.");
        let leading_zeros = (-sci_exp - 1) as usize;
        for _ in 0..leading_zeros {
            out.push('0');
        }
        for &b in &digits[..len] {
            out.push(b as char);
        }
    } else {
        out.push(digits[0] as char);
        out.push('.');
        if len == 1 {
            out.push('0');
        } else {
            for &b in &digits[1..len] {
                out.push(b as char);
            }
        }
        out.push('E');
        push_i32(&mut out, sci_exp);
    }

    out
}

#[inline]
fn push_i32(out: &mut String, val: i32) {
    if val < 0 {
        out.push('-');
    }
    let mut n = val.unsigned_abs();
    if n == 0 {
        out.push('0');
        return;
    }
    let mut rev = [0u8; 10];
    let mut len = 0usize;
    while n > 0 {
        rev[len] = b'0' + (n % 10) as u8;
        n /= 10;
        len += 1;
    }
    for i in (0..len).rev() {
        out.push(rev[i] as char);
    }
}

/// Precomputed `ceil(10^e * 2^(127 - floor_log2_pow10(e)))` for `e` in `-292..=324`.
#[allow(clippy::unreadable_literal)]
const POW10_G: [u128; 617] = [
    0xff77b1fcbebcdc4f25e8e89c13bb0f7b, // 10^-292
    0x9faacf3df73609b177b191618c54e9ad, // 10^-291
    0xc795830d75038c1dd59df5b9ef6a2418, // 10^-290
    0xf97ae3d0d2446f254b0573286b44ad1e, // 10^-289
    0x9becce62836ac5774ee367f9430aec33, // 10^-288
    0xc2e801fb244576d5229c41f793cda740, // 10^-287
    0xf3a20279ed56d48a6b43527578c11110, // 10^-286
    0x9845418c345644d6830a13896b78aaaa, // 10^-285
    0xbe5691ef416bd60c23cc986bc656d554, // 10^-284
    0xedec366b11c6cb8f2cbfbe86b7ec8aa9, // 10^-283
    0x94b3a202eb1c3f397bf7d71432f3d6aa, // 10^-282
    0xb9e08a83a5e34f07daf5ccd93fb0cc54, // 10^-281
    0xe858ad248f5c22c9d1b3400f8f9cff69, // 10^-280
    0x91376c36d99995be23100809b9c21fa2, // 10^-279
    0xb58547448ffffb2dabd40a0c2832a78b, // 10^-278
    0xe2e69915b3fff9f916c90c8f323f516d, // 10^-277
    0x8dd01fad907ffc3bae3da7d97f6792e4, // 10^-276
    0xb1442798f49ffb4a99cd11cfdf41779d, // 10^-275
    0xdd95317f31c7fa1d40405643d711d584, // 10^-274
    0x8a7d3eef7f1cfc52482835ea666b2573, // 10^-273
    0xad1c8eab5ee43b66da3243650005eed0, // 10^-272
    0xd863b256369d4a4090bed43e40076a83, // 10^-271
    0x873e4f75e2224e685a7744a6e804a292, // 10^-270
    0xa90de3535aaae202711515d0a205cb37, // 10^-269
    0xd3515c2831559a830d5a5b44ca873e04, // 10^-268
    0x8412d9991ed58091e858790afe9486c3, // 10^-267
    0xa5178fff668ae0b6626e974dbe39a873, // 10^-266
    0xce5d73ff402d98e3fb0a3d212dc81290, // 10^-265
    0x80fa687f881c7f8e7ce66634bc9d0b9a, // 10^-264
    0xa139029f6a239f721c1fffc1ebc44e81, // 10^-263
    0xc987434744ac874ea327ffb266b56221, // 10^-262
    0xfbe9141915d7a9224bf1ff9f0062baa9, // 10^-261
    0x9d71ac8fada6c9b56f773fc3603db4aa, // 10^-260
    0xc4ce17b399107c22cb550fb4384d21d4, // 10^-259
    0xf6019da07f549b2b7e2a53a146606a49, // 10^-258
    0x99c102844f94e0fb2eda7444cbfc426e, // 10^-257
    0xc0314325637a1939fa911155fefb5309, // 10^-256
    0xf03d93eebc589f88793555ab7eba27cb, // 10^-255
    0x96267c7535b763b54bc1558b2f3458df, // 10^-254
    0xbbb01b9283253ca29eb1aaedfb016f17, // 10^-253
    0xea9c227723ee8bcb465e15a979c1cadd, // 10^-252
    0x92a1958a7675175f0bfacd89ec191eca, // 10^-251
    0xb749faed14125d36cef980ec671f667c, // 10^-250
    0xe51c79a85916f48482b7e12780e7401b, // 10^-249
    0x8f31cc0937ae58d2d1b2ecb8b0908811, // 10^-248
    0xb2fe3f0b8599ef07861fa7e6dcb4aa16, // 10^-247
    0xdfbdcece67006ac967a791e093e1d49b, // 10^-246
    0x8bd6a141006042bde0c8bb2c5c6d24e1, // 10^-245
    0xaecc49914078536d58fae9f773886e19, // 10^-244
    0xda7f5bf590966848af39a475506a899f, // 10^-243
    0x888f99797a5e012d6d8406c952429604, // 10^-242
    0xaab37fd7d8f58178c8e5087ba6d33b84, // 10^-241
    0xd5605fcdcf32e1d6fb1e4a9a90880a65, // 10^-240
    0x855c3be0a17fcd265cf2eea09a550680, // 10^-239
    0xa6b34ad8c9dfc06ff42faa48c0ea481f, // 10^-238
    0xd0601d8efc57b08bf13b94daf124da27, // 10^-237
    0x823c12795db6ce5776c53d08d6b70859, // 10^-236
    0xa2cb1717b52481ed54768c4b0c64ca6f, // 10^-235
    0xcb7ddcdda26da268a9942f5dcf7dfd0a, // 10^-234
    0xfe5d54150b090b02d3f93b35435d7c4d, // 10^-233
    0x9efa548d26e5a6e1c47bc5014a1a6db0, // 10^-232
    0xc6b8e9b0709f109a359ab6419ca1091c, // 10^-231
    0xf867241c8cc6d4c0c30163d203c94b63, // 10^-230
    0x9b407691d7fc44f879e0de63425dcf1e, // 10^-229
    0xc21094364dfb5636985915fc12f542e5, // 10^-228
    0xf294b943e17a2bc43e6f5b7b17b2939e, // 10^-227
    0x979cf3ca6cec5b5aa705992ceecf9c43, // 10^-226
    0xbd8430bd0827723150c6ff782a838354, // 10^-225
    0xece53cec4a314ebda4f8bf5635246429, // 10^-224
    0x940f4613ae5ed136871b7795e136be9a, // 10^-223
    0xb913179899f6858428e2557b59846e40, // 10^-222
    0xe757dd7ec07426e5331aeada2fe589d0, // 10^-221
    0x9096ea6f3848984f3ff0d2c85def7622, // 10^-220
    0xb4bca50b065abe630fed077a756b53aa, // 10^-219
    0xe1ebce4dc7f16dfbd3e8495912c62895, // 10^-218
    0x8d3360f09cf6e4bd64712dd7abbbd95d, // 10^-217
    0xb080392cc4349decbd8d794d96aacfb4, // 10^-216
    0xdca04777f541c567ecf0d7a0fc5583a1, // 10^-215
    0x89e42caaf9491b60f41686c49db57245, // 10^-214
    0xac5d37d5b79b6239311c2875c522ced6, // 10^-213
    0xd77485cb25823ac77d633293366b828c, // 10^-212
    0x86a8d39ef77164bcae5dff9c02033198, // 10^-211
    0xa8530886b54dbdebd9f57f830283fdfd, // 10^-210
    0xd267caa862a12d66d072df63c324fd7c, // 10^-209
    0x8380dea93da4bc604247cb9e59f71e6e, // 10^-208
    0xa46116538d0deb7852d9be85f074e609, // 10^-207
    0xcd795be87051665667902e276c921f8c, // 10^-206
    0x806bd9714632dff600ba1cd8a3db53b7, // 10^-205
    0xa086cfcd97bf97f380e8a40eccd228a5, // 10^-204
    0xc8a883c0fdaf7df06122cd128006b2ce, // 10^-203
    0xfad2a4b13d1b5d6c796b805720085f82, // 10^-202
    0x9cc3a6eec6311a63cbe3303674053bb1, // 10^-201
    0xc3f490aa77bd60fcbedbfc4411068a9d, // 10^-200
    0xf4f1b4d515acb93bee92fb5515482d45, // 10^-199
    0x991711052d8bf3c5751bdd152d4d1c4b, // 10^-198
    0xbf5cd54678eef0b6d262d45a78a0635e, // 10^-197
    0xef340a98172aace486fb897116c87c35, // 10^-196
    0x9580869f0e7aac0ed45d35e6ae3d4da1, // 10^-195
    0xbae0a846d21957128974836059cca10a, // 10^-194
    0xe998d258869facd72bd1a438703fc94c, // 10^-193
    0x91ff83775423cc067b6306a34627ddd0, // 10^-192
    0xb67f6455292cbf081a3bc84c17b1d543, // 10^-191
    0xe41f3d6a7377eeca20caba5f1d9e4a94, // 10^-190
    0x8e938662882af53e547eb47b7282ee9d, // 10^-189
    0xb23867fb2a35b28de99e619a4f23aa44, // 10^-188
    0xdec681f9f4c31f316405fa00e2ec94d5, // 10^-187
    0x8b3c113c38f9f37ede83bc408dd3dd05, // 10^-186
    0xae0b158b4738705e9624ab50b148d446, // 10^-185
    0xd98ddaee19068c763badd624dd9b0958, // 10^-184
    0x87f8a8d4cfa417c9e54ca5d70a80e5d7, // 10^-183
    0xa9f6d30a038d1dbc5e9fcf4ccd211f4d, // 10^-182
    0xd47487cc8470652b7647c32000696720, // 10^-181
    0x84c8d4dfd2c63f3b29ecd9f40041e074, // 10^-180
    0xa5fb0a17c777cf09f468107100525891, // 10^-179
    0xcf79cc9db955c2cc7182148d4066eeb5, // 10^-178
    0x81ac1fe293d599bfc6f14cd848405531, // 10^-177
    0xa21727db38cb002fb8ada00e5a506a7d, // 10^-176
    0xca9cf1d206fdc03ba6d90811f0e4851d, // 10^-175
    0xfd442e4688bd304a908f4a166d1da664, // 10^-174
    0x9e4a9cec15763e2e9a598e4e043287ff, // 10^-173
    0xc5dd44271ad3cdba40eff1e1853f29fe, // 10^-172
    0xf7549530e188c128d12bee59e68ef47d, // 10^-171
    0x9a94dd3e8cf578b982bb74f8301958cf, // 10^-170
    0xc13a148e3032d6e7e36a52363c1faf02, // 10^-169
    0xf18899b1bc3f8ca1dc44e6c3cb279ac2, // 10^-168
    0x96f5600f15a7b7e529ab103a5ef8c0ba, // 10^-167
    0xbcb2b812db11a5de7415d448f6b6f0e8, // 10^-166
    0xebdf661791d60f56111b495b3464ad22, // 10^-165
    0x936b9fcebb25c995cab10dd900beec35, // 10^-164
    0xb84687c269ef3bfb3d5d514f40eea743, // 10^-163
    0xe65829b3046b0afa0cb4a5a3112a5113, // 10^-162
    0x8ff71a0fe2c2e6dc47f0e785eaba72ac, // 10^-161
    0xb3f4e093db73a09359ed216765690f57, // 10^-160
    0xe0f218b8d25088b8306869c13ec3532d, // 10^-159
    0x8c974f73837255731e414218c73a13fc, // 10^-158
    0xafbd2350644eeacfe5d1929ef90898fb, // 10^-157
    0xdbac6c247d62a583df45f746b74abf3a, // 10^-156
    0x894bc396ce5da7726b8bba8c328eb784, // 10^-155
    0xab9eb47c81f5114f066ea92f3f326565, // 10^-154
    0xd686619ba27255a2c80a537b0efefebe, // 10^-153
    0x8613fd0145877585bd06742ce95f5f37, // 10^-152
    0xa798fc4196e952e72c48113823b73705, // 10^-151
    0xd17f3b51fca3a7a0f75a15862ca504c6, // 10^-150
    0x82ef85133de648c49a984d73dbe722fc, // 10^-149
    0xa3ab66580d5fdaf5c13e60d0d2e0ebbb, // 10^-148
    0xcc963fee10b7d1b3318df905079926a9, // 10^-147
    0xffbbcfe994e5c61ffdf17746497f7053, // 10^-146
    0x9fd561f1fd0f9bd3feb6ea8bedefa634, // 10^-145
    0xc7caba6e7c5382c8fe64a52ee96b8fc1, // 10^-144
    0xf9bd690a1b68637b3dfdce7aa3c673b1, // 10^-143
    0x9c1661a651213e2d06bea10ca65c084f, // 10^-142
    0xc31bfa0fe5698db8486e494fcff30a63, // 10^-141
    0xf3e2f893dec3f1265a89dba3c3efccfb, // 10^-140
    0x986ddb5c6b3a76b7f89629465a75e01d, // 10^-139
    0xbe89523386091465f6bbb397f1135824, // 10^-138
    0xee2ba6c0678b597f746aa07ded582e2d, // 10^-137
    0x94db483840b717efa8c2a44eb4571cdd, // 10^-136
    0xba121a4650e4ddeb92f34d62616ce414, // 10^-135
    0xe896a0d7e51e156677b020baf9c81d18, // 10^-134
    0x915e2486ef32cd600ace1474dc1d122f, // 10^-133
    0xb5b5ada8aaff80b80d819992132456bb, // 10^-132
    0xe3231912d5bf60e610e1fff697ed6c6a, // 10^-131
    0x8df5efabc5979c8fca8d3ffa1ef463c2, // 10^-130
    0xb1736b96b6fd83b3bd308ff8a6b17cb3, // 10^-129
    0xddd0467c64bce4a0ac7cb3f6d05ddbdf, // 10^-128
    0x8aa22c0dbef60ee46bcdf07a423aa96c, // 10^-127
    0xad4ab7112eb3929d86c16c98d2c953c7, // 10^-126
    0xd89d64d57a607744e871c7bf077ba8b8, // 10^-125
    0x87625f056c7c4a8b11471cd764ad4973, // 10^-124
    0xa93af6c6c79b5d2dd598e40d3dd89bd0, // 10^-123
    0xd389b478798234794aff1d108d4ec2c4, // 10^-122
    0x843610cb4bf160cbcedf722a585139bb, // 10^-121
    0xa54394fe1eedb8fec2974eb4ee658829, // 10^-120
    0xce947a3da6a9273e733d226229feea33, // 10^-119
    0x811ccc668829b8870806357d5a3f5260, // 10^-118
    0xa163ff802a3426a8ca07c2dcb0cf26f8, // 10^-117
    0xc9bcff6034c13052fc89b393dd02f0b6, // 10^-116
    0xfc2c3f3841f17c67bbac2078d443ace3, // 10^-115
    0x9d9ba7832936edc0d54b944b84aa4c0e, // 10^-114
    0xc5029163f384a9310a9e795e65d4df12, // 10^-113
    0xf64335bcf065d37d4d4617b5ff4a16d6, // 10^-112
    0x99ea0196163fa42e504bced1bf8e4e46, // 10^-111
    0xc06481fb9bcf8d39e45ec2862f71e1d7, // 10^-110
    0xf07da27a82c370885d767327bb4e5a4d, // 10^-109
    0x964e858c91ba26553a6a07f8d510f870, // 10^-108
    0xbbe226efb628afea890489f70a55368c, // 10^-107
    0xeadab0aba3b2dbe52b45ac74ccea842f, // 10^-106
    0x92c8ae6b464fc96f3b0b8bc90012929e, // 10^-105
    0xb77ada0617e3bbcb09ce6ebb40173745, // 10^-104
    0xe55990879ddcaabdcc420a6a101d0516, // 10^-103
    0x8f57fa54c2a9eab69fa946824a12232e, // 10^-102
    0xb32df8e9f354656447939822dc96abfa, // 10^-101
    0xdff9772470297ebd59787e2b93bc56f8, // 10^-100
    0x8bfbea76c619ef3657eb4edb3c55b65b, // 10^-99
    0xaefae51477a06b03ede622920b6b23f2, // 10^-98
    0xdab99e59958885c4e95fab368e45ecee, // 10^-97
    0x88b402f7fd75539b11dbcb0218ebb415, // 10^-96
    0xaae103b5fcd2a881d652bdc29f26a11a, // 10^-95
    0xd59944a37c0752a24be76d3346f04960, // 10^-94
    0x857fcae62d8493a56f70a4400c562ddc, // 10^-93
    0xa6dfbd9fb8e5b88ecb4ccd500f6bb953, // 10^-92
    0xd097ad07a71f26b27e2000a41346a7a8, // 10^-91
    0x825ecc24c873782f8ed400668c0c28c9, // 10^-90
    0xa2f67f2dfa90563b728900802f0f32fb, // 10^-89
    0xcbb41ef979346bca4f2b40a03ad2ffba, // 10^-88
    0xfea126b7d78186bce2f610c84987bfa9, // 10^-87
    0x9f24b832e6b0f4360dd9ca7d2df4d7ca, // 10^-86
    0xc6ede63fa05d314391503d1c79720dbc, // 10^-85
    0xf8a95fcf88747d9475a44c6397ce912b, // 10^-84
    0x9b69dbe1b548ce7cc986afbe3ee11abb, // 10^-83
    0xc24452da229b021bfbe85badce996169, // 10^-82
    0xf2d56790ab41c2a2fae27299423fb9c4, // 10^-81
    0x97c560ba6b0919a5dccd879fc967d41b, // 10^-80
    0xbdb6b8e905cb600f5400e987bbc1c921, // 10^-79
    0xed246723473e3813290123e9aab23b69, // 10^-78
    0x9436c0760c86e30bf9a0b6720aaf6522, // 10^-77
    0xb94470938fa89bcef808e40e8d5b3e6a, // 10^-76
    0xe7958cb87392c2c2b60b1d1230b20e05, // 10^-75
    0x90bd77f3483bb9b9b1c6f22b5e6f48c3, // 10^-74
    0xb4ecd5f01a4aa8281e38aeb6360b1af4, // 10^-73
    0xe2280b6c20dd523225c6da63c38de1b1, // 10^-72
    0x8d590723948a535f579c487e5a38ad0f, // 10^-71
    0xb0af48ec79ace8372d835a9df0c6d852, // 10^-70
    0xdcdb1b2798182244f8e431456cf88e66, // 10^-69
    0x8a08f0f8bf0f156b1b8e9ecb641b5900, // 10^-68
    0xac8b2d36eed2dac5e272467e3d222f40, // 10^-67
    0xd7adf884aa8791775b0ed81dcc6abb10, // 10^-66
    0x86ccbb52ea94baea98e947129fc2b4ea, // 10^-65
    0xa87fea27a539e9a53f2398d747b36225, // 10^-64
    0xd29fe4b18e88640e8eec7f0d19a03aae, // 10^-63
    0x83a3eeeef9153e891953cf68300424ad, // 10^-62
    0xa48ceaaab75a8e2b5fa8c3423c052dd8, // 10^-61
    0xcdb02555653131b63792f412cb06794e, // 10^-60
    0x808e17555f3ebf11e2bbd88bbee40bd1, // 10^-59
    0xa0b19d2ab70e6ed65b6aceaeae9d0ec5, // 10^-58
    0xc8de047564d20a8bf245825a5a445276, // 10^-57
    0xfb158592be068d2eeed6e2f0f0d56713, // 10^-56
    0x9ced737bb6c4183d55464dd69685606c, // 10^-55
    0xc428d05aa4751e4caa97e14c3c26b887, // 10^-54
    0xf53304714d9265dfd53dd99f4b3066a9, // 10^-53
    0x993fe2c6d07b7fabe546a8038efe402a, // 10^-52
    0xbf8fdb78849a5f96de98520472bdd034, // 10^-51
    0xef73d256a5c0f77c963e66858f6d4441, // 10^-50
    0x95a8637627989aaddde7001379a44aa9, // 10^-49
    0xbb127c53b17ec1595560c018580d5d53, // 10^-48
    0xe9d71b689dde71afaab8f01e6e10b4a7, // 10^-47
    0x9226712162ab070dcab3961304ca70e9, // 10^-46
    0xb6b00d69bb55c8d13d607b97c5fd0d23, // 10^-45
    0xe45c10c42a2b3b058cb89a7db77c506b, // 10^-44
    0x8eb98a7a9a5b04e377f3608e92adb243, // 10^-43
    0xb267ed1940f1c61c55f038b237591ed4, // 10^-42
    0xdf01e85f912e37a36b6c46dec52f6689, // 10^-41
    0x8b61313bbabce2c62323ac4b3b3da016, // 10^-40
    0xae397d8aa96c1b77abec975e0a0d081b, // 10^-39
    0xd9c7dced53c7225596e7bd358c904a22, // 10^-38
    0x881cea14545c75757e50d64177da2e55, // 10^-37
    0xaa242499697392d2dde50bd1d5d0b9ea, // 10^-36
    0xd4ad2dbfc3d07787955e4ec64b44e865, // 10^-35
    0x84ec3c97da624ab4bd5af13bef0b113f, // 10^-34
    0xa6274bbdd0fadd61ecb1ad8aeacdd58f, // 10^-33
    0xcfb11ead453994ba67de18eda5814af3, // 10^-32
    0x81ceb32c4b43fcf480eacf948770ced8, // 10^-31
    0xa2425ff75e14fc31a1258379a94d028e, // 10^-30
    0xcad2f7f5359a3b3e096ee45813a04331, // 10^-29
    0xfd87b5f28300ca0d8bca9d6e188853fd, // 10^-28
    0x9e74d1b791e07e48775ea264cf55347e, // 10^-27
    0xc612062576589dda95364afe032a819e, // 10^-26
    0xf79687aed3eec5513a83ddbd83f52205, // 10^-25
    0x9abe14cd44753b52c4926a9672793543, // 10^-24
    0xc16d9a0095928a2775b7053c0f178294, // 10^-23
    0xf1c90080baf72cb15324c68b12dd6339, // 10^-22
    0x971da05074da7beed3f6fc16ebca5e04, // 10^-21
    0xbce5086492111aea88f4bb1ca6bcf585, // 10^-20
    0xec1e4a7db69561a52b31e9e3d06c32e6, // 10^-19
    0x9392ee8e921d5d073aff322e62439fd0, // 10^-18
    0xb877aa3236a4b44909befeb9fad487c3, // 10^-17
    0xe69594bec44de15b4c2ebe687989a9b4, // 10^-16
    0x901d7cf73ab0acd90f9d37014bf60a11, // 10^-15
    0xb424dc35095cd80f538484c19ef38c95, // 10^-14
    0xe12e13424bb40e132865a5f206b06fba, // 10^-13
    0x8cbccc096f5088cbf93f87b7442e45d4, // 10^-12
    0xafebff0bcb24aafef78f69a51539d749, // 10^-11
    0xdbe6fecebdedd5beb573440e5a884d1c, // 10^-10
    0x89705f4136b4a59731680a88f8953031, // 10^-9
    0xabcc77118461cefcfdc20d2b36ba7c3e, // 10^-8
    0xd6bf94d5e57a42bc3d32907604691b4d, // 10^-7
    0x8637bd05af6c69b5a63f9a49c2c1b110, // 10^-6
    0xa7c5ac471b4784230fcf80dc33721d54, // 10^-5
    0xd1b71758e219652bd3c36113404ea4a9, // 10^-4
    0x83126e978d4fdf3b645a1cac083126ea, // 10^-3
    0xa3d70a3d70a3d70a3d70a3d70a3d70a4, // 10^-2
    0xcccccccccccccccccccccccccccccccd, // 10^-1
    0x80000000000000000000000000000000, // 10^0
    0xa0000000000000000000000000000000, // 10^1
    0xc8000000000000000000000000000000, // 10^2
    0xfa000000000000000000000000000000, // 10^3
    0x9c400000000000000000000000000000, // 10^4
    0xc3500000000000000000000000000000, // 10^5
    0xf4240000000000000000000000000000, // 10^6
    0x98968000000000000000000000000000, // 10^7
    0xbebc2000000000000000000000000000, // 10^8
    0xee6b2800000000000000000000000000, // 10^9
    0x9502f900000000000000000000000000, // 10^10
    0xba43b740000000000000000000000000, // 10^11
    0xe8d4a510000000000000000000000000, // 10^12
    0x9184e72a000000000000000000000000, // 10^13
    0xb5e620f4800000000000000000000000, // 10^14
    0xe35fa931a00000000000000000000000, // 10^15
    0x8e1bc9bf040000000000000000000000, // 10^16
    0xb1a2bc2ec50000000000000000000000, // 10^17
    0xde0b6b3a764000000000000000000000, // 10^18
    0x8ac7230489e800000000000000000000, // 10^19
    0xad78ebc5ac6200000000000000000000, // 10^20
    0xd8d726b7177a80000000000000000000, // 10^21
    0x878678326eac90000000000000000000, // 10^22
    0xa968163f0a57b4000000000000000000, // 10^23
    0xd3c21bcecceda1000000000000000000, // 10^24
    0x84595161401484a00000000000000000, // 10^25
    0xa56fa5b99019a5c80000000000000000, // 10^26
    0xcecb8f27f4200f3a0000000000000000, // 10^27
    0x813f3978f89409844000000000000000, // 10^28
    0xa18f07d736b90be55000000000000000, // 10^29
    0xc9f2c9cd04674edea400000000000000, // 10^30
    0xfc6f7c40458122964d00000000000000, // 10^31
    0x9dc5ada82b70b59df020000000000000, // 10^32
    0xc5371912364ce3056c28000000000000, // 10^33
    0xf684df56c3e01bc6c732000000000000, // 10^34
    0x9a130b963a6c115c3c7f400000000000, // 10^35
    0xc097ce7bc90715b34b9f100000000000, // 10^36
    0xf0bdc21abb48db201e86d40000000000, // 10^37
    0x96769950b50d88f41314448000000000, // 10^38
    0xbc143fa4e250eb3117d955a000000000, // 10^39
    0xeb194f8e1ae525fd5dcfab0800000000, // 10^40
    0x92efd1b8d0cf37be5aa1cae500000000, // 10^41
    0xb7abc627050305adf14a3d9e40000000, // 10^42
    0xe596b7b0c643c7196d9ccd05d0000000, // 10^43
    0x8f7e32ce7bea5c6fe4820023a2000000, // 10^44
    0xb35dbf821ae4f38bdda2802c8a800000, // 10^45
    0xe0352f62a19e306ed50b2037ad200000, // 10^46
    0x8c213d9da502de454526f422cc340000, // 10^47
    0xaf298d050e4395d69670b12b7f410000, // 10^48
    0xdaf3f04651d47b4c3c0cdd765f114000, // 10^49
    0x88d8762bf324cd0fa5880a69fb6ac800, // 10^50
    0xab0e93b6efee00538eea0d047a457a00, // 10^51
    0xd5d238a4abe9806872a4904598d6d880, // 10^52
    0x85a36366eb71f04147a6da2b7f864750, // 10^53
    0xa70c3c40a64e6c51999090b65f67d924, // 10^54
    0xd0cf4b50cfe20765fff4b4e3f741cf6d, // 10^55
    0x82818f1281ed449fbff8f10e7a8921a5, // 10^56
    0xa321f2d7226895c7aff72d52192b6a0e, // 10^57
    0xcbea6f8ceb02bb399bf4f8a69f764491, // 10^58
    0xfee50b7025c36a0802f236d04753d5b5, // 10^59
    0x9f4f2726179a224501d762422c946591, // 10^60
    0xc722f0ef9d80aad6424d3ad2b7b97ef6, // 10^61
    0xf8ebad2b84e0d58bd2e0898765a7deb3, // 10^62
    0x9b934c3b330c857763cc55f49f88eb30, // 10^63
    0xc2781f49ffcfa6d53cbf6b71c76b25fc, // 10^64
    0xf316271c7fc3908a8bef464e3945ef7b, // 10^65
    0x97edd871cfda3a5697758bf0e3cbb5ad, // 10^66
    0xbde94e8e43d0c8ec3d52eeed1cbea318, // 10^67
    0xed63a231d4c4fb274ca7aaa863ee4bde, // 10^68
    0x945e455f24fb1cf88fe8caa93e74ef6b, // 10^69
    0xb975d6b6ee39e436b3e2fd538e122b45, // 10^70
    0xe7d34c64a9c85d4460dbbca87196b617, // 10^71
    0x90e40fbeea1d3a4abc8955e946fe31ce, // 10^72
    0xb51d13aea4a488dd6babab6398bdbe42, // 10^73
    0xe264589a4dcdab14c696963c7eed2dd2, // 10^74
    0x8d7eb76070a08aecfc1e1de5cf543ca3, // 10^75
    0xb0de65388cc8ada83b25a55f43294bcc, // 10^76
    0xdd15fe86affad91249ef0eb713f39ebf, // 10^77
    0x8a2dbf142dfcc7ab6e3569326c784338, // 10^78
    0xacb92ed9397bf99649c2c37f07965405, // 10^79
    0xd7e77a8f87daf7fbdc33745ec97be907, // 10^80
    0x86f0ac99b4e8dafd69a028bb3ded71a4, // 10^81
    0xa8acd7c0222311bcc40832ea0d68ce0d, // 10^82
    0xd2d80db02aabd62bf50a3fa490c30191, // 10^83
    0x83c7088e1aab65db792667c6da79e0fb, // 10^84
    0xa4b8cab1a1563f52577001b891185939, // 10^85
    0xcde6fd5e09abcf26ed4c0226b55e6f87, // 10^86
    0x80b05e5ac60b6178544f8158315b05b5, // 10^87
    0xa0dc75f1778e39d6696361ae3db1c722, // 10^88
    0xc913936dd571c84c03bc3a19cd1e38ea, // 10^89
    0xfb5878494ace3a5f04ab48a04065c724, // 10^90
    0x9d174b2dcec0e47b62eb0d64283f9c77, // 10^91
    0xc45d1df942711d9a3ba5d0bd324f8395, // 10^92
    0xf5746577930d6500ca8f44ec7ee3647a, // 10^93
    0x9968bf6abbe85f207e998b13cf4e1ecc, // 10^94
    0xbfc2ef456ae276e89e3fedd8c321a67f, // 10^95
    0xefb3ab16c59b14a2c5cfe94ef3ea101f, // 10^96
    0x95d04aee3b80ece5bba1f1d158724a13, // 10^97
    0xbb445da9ca61281f2a8a6e45ae8edc98, // 10^98
    0xea1575143cf97226f52d09d71a3293be, // 10^99
    0x924d692ca61be758593c2626705f9c57, // 10^100
    0xb6e0c377cfa2e12e6f8b2fb00c77836d, // 10^101
    0xe498f455c38b997a0b6dfb9c0f956448, // 10^102
    0x8edf98b59a373fec4724bd4189bd5ead, // 10^103
    0xb2977ee300c50fe758edec91ec2cb658, // 10^104
    0xdf3d5e9bc0f653e12f2967b66737e3ee, // 10^105
    0x8b865b215899f46cbd79e0d20082ee75, // 10^106
    0xae67f1e9aec07187ecd8590680a3aa12, // 10^107
    0xda01ee641a708de9e80e6f4820cc9496, // 10^108
    0x884134fe908658b23109058d147fdcde, // 10^109
    0xaa51823e34a7eedebd4b46f0599fd416, // 10^110
    0xd4e5e2cdc1d1ea966c9e18ac7007c91b, // 10^111
    0x850fadc09923329e03e2cf6bc604ddb1, // 10^112
    0xa6539930bf6bff4584db8346b786151d, // 10^113
    0xcfe87f7cef46ff16e612641865679a64, // 10^114
    0x81f14fae158c5f6e4fcb7e8f3f60c07f, // 10^115
    0xa26da3999aef7749e3be5e330f38f09e, // 10^116
    0xcb090c8001ab551c5cadf5bfd3072cc6, // 10^117
    0xfdcb4fa002162a6373d9732fc7c8f7f7, // 10^118
    0x9e9f11c4014dda7e2867e7fddcdd9afb, // 10^119
    0xc646d63501a1511db281e1fd541501b9, // 10^120
    0xf7d88bc24209a5651f225a7ca91a4227, // 10^121
    0x9ae757596946075f3375788de9b06959, // 10^122
    0xc1a12d2fc39789370052d6b1641c83af, // 10^123
    0xf209787bb47d6b84c0678c5dbd23a49b, // 10^124
    0x9745eb4d50ce6332f840b7ba963646e1, // 10^125
    0xbd176620a501fbffb650e5a93bc3d899, // 10^126
    0xec5d3fa8ce427affa3e51f138ab4cebf, // 10^127
    0x93ba47c980e98cdfc66f336c36b10138, // 10^128
    0xb8a8d9bbe123f017b80b0047445d4185, // 10^129
    0xe6d3102ad96cec1da60dc059157491e6, // 10^130
    0x9043ea1ac7e4139287c89837ad68db30, // 10^131
    0xb454e4a179dd187729babe4598c311fc, // 10^132
    0xe16a1dc9d8545e94f4296dd6fef3d67b, // 10^133
    0x8ce2529e2734bb1d1899e4a65f58660d, // 10^134
    0xb01ae745b101e9e45ec05dcff72e7f90, // 10^135
    0xdc21a1171d42645d76707543f4fa1f74, // 10^136
    0x899504ae72497eba6a06494a791c53a9, // 10^137
    0xabfa45da0edbde690487db9d17636893, // 10^138
    0xd6f8d7509292d60345a9d2845d3c42b7, // 10^139
    0x865b86925b9bc5c20b8a2392ba45a9b3, // 10^140
    0xa7f26836f282b7328e6cac7768d7141f, // 10^141
    0xd1ef0244af2364ff3207d795430cd927, // 10^142
    0x8335616aed761f1f7f44e6bd49e807b9, // 10^143
    0xa402b9c5a8d3a6e75f16206c9c6209a7, // 10^144
    0xcd036837130890a136dba887c37a8c10, // 10^145
    0x802221226be55a64c2494954da2c978a, // 10^146
    0xa02aa96b06deb0fdf2db9baa10b7bd6d, // 10^147
    0xc83553c5c8965d3d6f92829494e5acc8, // 10^148
    0xfa42a8b73abbf48ccb772339ba1f17fa, // 10^149
    0x9c69a97284b578d7ff2a760414536efc, // 10^150
    0xc38413cf25e2d70dfef5138519684abb, // 10^151
    0xf46518c2ef5b8cd17eb258665fc25d6a, // 10^152
    0x98bf2f79d5993802ef2f773ffbd97a62, // 10^153
    0xbeeefb584aff8603aafb550ffacfd8fb, // 10^154
    0xeeaaba2e5dbf678495ba2a53f983cf39, // 10^155
    0x952ab45cfa97a0b2dd945a747bf26184, // 10^156
    0xba756174393d88df94f971119aeef9e5, // 10^157
    0xe912b9d1478ceb177a37cd5601aab85e, // 10^158
    0x91abb422ccb812eeac62e055c10ab33b, // 10^159
    0xb616a12b7fe617aa577b986b314d600a, // 10^160
    0xe39c49765fdf9d94ed5a7e85fda0b80c, // 10^161
    0x8e41ade9fbebc27d14588f13be847308, // 10^162
    0xb1d219647ae6b31c596eb2d8ae258fc9, // 10^163
    0xde469fbd99a05fe36fca5f8ed9aef3bc, // 10^164
    0x8aec23d680043bee25de7bb9480d5855, // 10^165
    0xada72ccc20054ae9af561aa79a10ae6b, // 10^166
    0xd910f7ff28069da41b2ba1518094da05, // 10^167
    0x87aa9aff7904228690fb44d2f05d0843, // 10^168
    0xa99541bf57452b28353a1607ac744a54, // 10^169
    0xd3fa922f2d1675f242889b8997915ce9, // 10^170
    0x847c9b5d7c2e09b769956135febada12, // 10^171
    0xa59bc234db398c2543fab9837e699096, // 10^172
    0xcf02b2c21207ef2e94f967e45e03f4bc, // 10^173
    0x8161afb94b44f57d1d1be0eebac278f6, // 10^174
    0xa1ba1ba79e1632dc6462d92a69731733, // 10^175
    0xca28a291859bbf937d7b8f7503cfdcff, // 10^176
    0xfcb2cb35e702af785cda735244c3d43f, // 10^177
    0x9defbf01b061adab3a0888136afa64a8, // 10^178
    0xc56baec21c7a1916088aaa1845b8fdd1, // 10^179
    0xf6c69a72a3989f5b8aad549e57273d46, // 10^180
    0x9a3c2087a63f639936ac54e2f678864c, // 10^181
    0xc0cb28a98fcf3c7f84576a1bb416a7de, // 10^182
    0xf0fdf2d3f3c30b9f656d44a2a11c51d6, // 10^183
    0x969eb7c47859e7439f644ae5a4b1b326, // 10^184
    0xbc4665b596706114873d5d9f0dde1fef, // 10^185
    0xeb57ff22fc0c7959a90cb506d155a7eb, // 10^186
    0x9316ff75dd87cbd809a7f12442d588f3, // 10^187
    0xb7dcbf5354e9bece0c11ed6d538aeb30, // 10^188
    0xe5d3ef282a242e818f1668c8a86da5fb, // 10^189
    0x8fa475791a569d10f96e017d694487bd, // 10^190
    0xb38d92d760ec445537c981dcc395a9ad, // 10^191
    0xe070f78d3927556a85bbe253f47b1418, // 10^192
    0x8c469ab843b8956293956d7478ccec8f, // 10^193
    0xaf58416654a6babb387ac8d1970027b3, // 10^194
    0xdb2e51bfe9d0696a06997b05fcc0319f, // 10^195
    0x88fcf317f22241e2441fece3bdf81f04, // 10^196
    0xab3c2fddeeaad25ad527e81cad7626c4, // 10^197
    0xd60b3bd56a5586f18a71e223d8d3b075, // 10^198
    0x85c7056562757456f6872d5667844e4a, // 10^199
    0xa738c6bebb12d16cb428f8ac016561dc, // 10^200
    0xd106f86e69d785c7e13336d701beba53, // 10^201
    0x82a45b450226b39cecc0024661173474, // 10^202
    0xa34d721642b0608427f002d7f95d0191, // 10^203
    0xcc20ce9bd35c78a531ec038df7b441f5, // 10^204
    0xff290242c83396ce7e67047175a15272, // 10^205
    0x9f79a169bd203e410f0062c6e984d387, // 10^206
    0xc75809c42c684dd152c07b78a3e60869, // 10^207
    0xf92e0c3537826145a7709a56ccdf8a83, // 10^208
    0x9bbcc7a142b17ccb88a66076400bb692, // 10^209
    0xc2abf989935ddbfe6acff893d00ea436, // 10^210
    0xf356f7ebf83552fe0583f6b8c4124d44, // 10^211
    0x98165af37b2153dec3727a337a8b704b, // 10^212
    0xbe1bf1b059e9a8d6744f18c0592e4c5d, // 10^213
    0xeda2ee1c7064130c1162def06f79df74, // 10^214
    0x9485d4d1c63e8be78addcb5645ac2ba9, // 10^215
    0xb9a74a0637ce2ee16d953e2bd7173693, // 10^216
    0xe8111c87c5c1ba99c8fa8db6ccdd0438, // 10^217
    0x910ab1d4db9914a01d9c9892400a22a3, // 10^218
    0xb54d5e4a127f59c82503beb6d00cab4c, // 10^219
    0xe2a0b5dc971f303a2e44ae64840fd61e, // 10^220
    0x8da471a9de737e245ceaecfed289e5d3, // 10^221
    0xb10d8e1456105dad7425a83e872c5f48, // 10^222
    0xdd50f1996b947518d12f124e28f7771a, // 10^223
    0x8a5296ffe33cc92f82bd6b70d99aaa70, // 10^224
    0xace73cbfdc0bfb7b636cc64d1001550c, // 10^225
    0xd8210befd30efa5a3c47f7e05401aa4f, // 10^226
    0x8714a775e3e95c7865acfaec34810a72, // 10^227
    0xa8d9d1535ce3b3967f1839a741a14d0e, // 10^228
    0xd31045a8341ca07c1ede48111209a051, // 10^229
    0x83ea2b892091e44d934aed0aab460433, // 10^230
    0xa4e4b66b68b65d60f81da84d56178540, // 10^231
    0xce1de40642e3f4b936251260ab9d668f, // 10^232
    0x80d2ae83e9ce78f3c1d72b7c6b42601a, // 10^233
    0xa1075a24e4421730b24cf65b8612f820, // 10^234
    0xc94930ae1d529cfcdee033f26797b628, // 10^235
    0xfb9b7cd9a4a7443c169840ef017da3b2, // 10^236
    0x9d412e0806e88aa58e1f289560ee864f, // 10^237
    0xc491798a08a2ad4ef1a6f2bab92a27e3, // 10^238
    0xf5b5d7ec8acb58a2ae10af696774b1dc, // 10^239
    0x9991a6f3d6bf1765acca6da1e0a8ef2a, // 10^240
    0xbff610b0cc6edd3f17fd090a58d32af4, // 10^241
    0xeff394dcff8a948eddfc4b4cef07f5b1, // 10^242
    0x95f83d0a1fb69cd94abdaf101564f98f, // 10^243
    0xbb764c4ca7a4440f9d6d1ad41abe37f2, // 10^244
    0xea53df5fd18d551384c86189216dc5ee, // 10^245
    0x92746b9be2f8552c32fd3cf5b4e49bb5, // 10^246
    0xb7118682dbb66a773fbc8c33221dc2a2, // 10^247
    0xe4d5e82392a405150fabaf3feaa5334b, // 10^248
    0x8f05b1163ba6832d29cb4d87f2a7400f, // 10^249
    0xb2c71d5bca9023f8743e20e9ef511013, // 10^250
    0xdf78e4b2bd342cf6914da9246b255417, // 10^251
    0x8bab8eefb6409c1a1ad089b6c2f7548f, // 10^252
    0xae9672aba3d0c320a184ac2473b529b2, // 10^253
    0xda3c0f568cc4f3e8c9e5d72d90a2741f, // 10^254
    0x8865899617fb18717e2fa67c7a658893, // 10^255
    0xaa7eebfb9df9de8dddbb901b98feeab8, // 10^256
    0xd51ea6fa85785631552a74227f3ea566, // 10^257
    0x8533285c936b35ded53a88958f872760, // 10^258
    0xa67ff273b84603568a892abaf368f138, // 10^259
    0xd01fef10a657842c2d2b7569b0432d86, // 10^260
    0x8213f56a67f6b29b9c3b29620e29fc74, // 10^261
    0xa298f2c501f45f428349f3ba91b47b90, // 10^262
    0xcb3f2f7642717713241c70a936219a74, // 10^263
    0xfe0efb53d30dd4d7ed238cd383aa0111, // 10^264
    0x9ec95d1463e8a506f4363804324a40ab, // 10^265
    0xc67bb4597ce2ce48b143c6053edcd0d6, // 10^266
    0xf81aa16fdc1b81dadd94b7868e94050b, // 10^267
    0x9b10a4e5e9913128ca7cf2b4191c8327, // 10^268
    0xc1d4ce1f63f57d72fd1c2f611f63a3f1, // 10^269
    0xf24a01a73cf2dccfbc633b39673c8ced, // 10^270
    0x976e41088617ca01d5be0503e085d814, // 10^271
    0xbd49d14aa79dbc824b2d8644d8a74e19, // 10^272
    0xec9c459d51852ba2ddf8e7d60ed1219f, // 10^273
    0x93e1ab8252f33b45cabb90e5c942b504, // 10^274
    0xb8da1662e7b00a173d6a751f3b936244, // 10^275
    0xe7109bfba19c0c9d0cc512670a783ad5, // 10^276
    0x906a617d450187e227fb2b80668b24c6, // 10^277
    0xb484f9dc9641e9dab1f9f660802dedf7, // 10^278
    0xe1a63853bbd264515e7873f8a0396974, // 10^279
    0x8d07e33455637eb2db0b487b6423e1e9, // 10^280
    0xb049dc016abc5e5f91ce1a9a3d2cda63, // 10^281
    0xdc5c5301c56b75f77641a140cc7810fc, // 10^282
    0x89b9b3e11b6329baa9e904c87fcb0a9e, // 10^283
    0xac2820d9623bf429546345fa9fbdcd45, // 10^284
    0xd732290fbacaf133a97c177947ad4096, // 10^285
    0x867f59a9d4bed6c049ed8eabcccc485e, // 10^286
    0xa81f301449ee8c705c68f256bfff5a75, // 10^287
    0xd226fc195c6a2f8c73832eec6fff3112, // 10^288
    0x83585d8fd9c25db7c831fd53c5ff7eac, // 10^289
    0xa42e74f3d032f525ba3e7ca8b77f5e56, // 10^290
    0xcd3a1230c43fb26f28ce1bd2e55f35ec, // 10^291
    0x80444b5e7aa7cf857980d163cf5b81b4, // 10^292
    0xa0555e361951c366d7e105bcc3326220, // 10^293
    0xc86ab5c39fa634408dd9472bf3fefaa8, // 10^294
    0xfa856334878fc150b14f98f6f0feb952, // 10^295
    0x9c935e00d4b9d8d26ed1bf9a569f33d4, // 10^296
    0xc3b8358109e84f070a862f80ec4700c9, // 10^297
    0xf4a642e14c6262c8cd27bb612758c0fb, // 10^298
    0x98e7e9cccfbd7dbd8038d51cb897789d, // 10^299
    0xbf21e44003acdd2ce0470a63e6bd56c4, // 10^300
    0xeeea5d50049814781858ccfce06cac75, // 10^301
    0x95527a5202df0ccb0f37801e0c43ebc9, // 10^302
    0xbaa718e68396cffdd30560258f54e6bb, // 10^303
    0xe950df20247c83fd47c6b82ef32a206a, // 10^304
    0x91d28b7416cdd27e4cdc331d57fa5442, // 10^305
    0xb6472e511c81471de0133fe4adf8e953, // 10^306
    0xe3d8f9e563a198e558180fddd97723a7, // 10^307
    0x8e679c2f5e44ff8f570f09eaa7ea7649, // 10^308
    0xb201833b35d63f732cd2cc6551e513db, // 10^309
    0xde81e40a034bcf4ff8077f7ea65e58d2, // 10^310
    0x8b112e86420f6191fb04afaf27faf783, // 10^311
    0xadd57a27d29339f679c5db9af1f9b564, // 10^312
    0xd94ad8b1c738087418375281ae7822bd, // 10^313
    0x87cec76f1c8305488f2293910d0b15b6, // 10^314
    0xa9c2794ae3a3c69ab2eb3875504ddb23, // 10^315
    0xd433179d9c8cb8415fa60692a46151ec, // 10^316
    0x849feec281d7f328dbc7c41ba6bcd334, // 10^317
    0xa5c7ea73224deff312b9b522906c0801, // 10^318
    0xcf39e50feae16befd768226b34870a01, // 10^319
    0x81842f29f2cce375e6a1158300d46641, // 10^320
    0xa1e53af46f801c5360495ae3c1097fd1, // 10^321
    0xca5e89b18b602368385bb19cb14bdfc5, // 10^322
    0xfcf62c1dee382c4246729e03dd9ed7b6, // 10^323
    0x9e19db92b4e31ba96c07a2c26a8346d2, // 10^324
];

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{format_java_double, format_java_float};

    #[test]
    fn special_values() {
        assert_eq!(format_java_float(0x7fc0_0000), "NaN");
        assert_eq!(format_java_float(0xffc0_0000), "NaN");
        assert_eq!(format_java_float(0x7f80_0001), "NaN");
        assert_eq!(format_java_float(0x7f80_0000), "Infinity");
        assert_eq!(format_java_float(0xff80_0000), "-Infinity");
        assert_eq!(format_java_float(0x0000_0000), "0.0");
        assert_eq!(format_java_float(0x8000_0000), "-0.0");

        assert_eq!(format_java_double(0x7ff8_0000_0000_0000), "NaN");
        assert_eq!(format_java_double(0xfff8_0000_0000_0001), "NaN");
        assert_eq!(format_java_double(0x7ff0_0000_0000_0001), "NaN");
        assert_eq!(format_java_double(0x7ff0_0000_0000_0000), "Infinity");
        assert_eq!(format_java_double(0xfff0_0000_0000_0000), "-Infinity");
        assert_eq!(format_java_double(0x0000_0000_0000_0000), "0.0");
        assert_eq!(format_java_double(0x8000_0000_0000_0000), "-0.0");
    }

    #[test]
    fn key_constants_and_boundaries() {
        // Float extremes and thresholds
        assert_eq!(format_java_float(0x0000_0001), "1.4E-45");
        assert_eq!(format_java_float(0x8000_0001), "-1.4E-45");
        assert_eq!(format_java_float(0x0080_0000), "1.1754944E-38");
        assert_eq!(format_java_float(0x007f_ffff), "1.1754942E-38");
        assert_eq!(format_java_float(0x7f7f_ffff), "3.4028235E38");
        assert_eq!(format_java_float(0xff7f_ffff), "-3.4028235E38");
        assert_eq!(format_java_float(0x3a83_126f), "0.001");
        assert_eq!(format_java_float(0x3a83_126e), "9.999999E-4");
        assert_eq!(format_java_float(0x38d1_b717), "1.0E-4");
        assert_eq!(format_java_float(0x3a6b_edfa), "9.0E-4");
        assert_eq!(format_java_float(0x4b18_967f), "9999999.0");
        assert_eq!(format_java_float(0x4b18_9680), "1.0E7");
        assert_eq!(
            format_java_float(core::f32::consts::PI.to_bits()),
            "3.1415927"
        );
        assert_eq!(
            format_java_float(core::f32::consts::E.to_bits()),
            "2.7182817"
        );

        assert_eq!(format_java_float(0x4a6f_2525), "3918153.2");
        assert_eq!(format_java_float(0x4870_5868), "246113.62");
        assert_eq!(format_java_float(0x3980_0000), "2.4414062E-4");

        // Double extremes and thresholds
        assert_eq!(format_java_double(0x0000_0000_0000_0001), "4.9E-324");
        assert_eq!(format_java_double(0x8000_0000_0000_0001), "-4.9E-324");
        assert_eq!(
            format_java_double(0x0010_0000_0000_0000),
            "2.2250738585072014E-308"
        );
        assert_eq!(
            format_java_double(0x7fef_ffff_ffff_ffff),
            "1.7976931348623157E308"
        );
        assert_eq!(
            format_java_double(0xffef_ffff_ffff_ffff),
            "-1.7976931348623157E308"
        );
        assert_eq!(format_java_double(0x3f50_624d_d2f1_a9fc), "0.001");
        assert_eq!(format_java_double(0x3f1a_36e2_eb1c_432d), "1.0E-4");
        assert_eq!(format_java_double(0x4163_12cf_e000_0000), "9999999.0");
        assert_eq!(format_java_double(0x4163_12d0_0000_0000), "1.0E7");
        assert_eq!(
            format_java_double(core::f64::consts::PI.to_bits()),
            "3.141592653589793"
        );
        assert_eq!(
            format_java_double(core::f64::consts::E.to_bits()),
            "2.718281828459045"
        );
    }

    #[test]
    fn subnormal_transitions() {
        assert_eq!(format_java_float(1), "1.4E-45");
        assert_eq!(format_java_float(7), "9.8E-45");
        assert_eq!(format_java_float(8), "1.1E-44");
        assert_eq!(format_java_float(21), "2.9E-44");
        assert_eq!(format_java_float(71), "9.9E-44");
        assert_eq!(format_java_float(72), "1.01E-43");
        assert_eq!(format_java_float(713), "9.99E-43");
        assert_eq!(format_java_float(714), "1.0E-42");
        assert_eq!(format_java_float(715), "1.002E-42");

        assert_eq!(format_java_double(1), "4.9E-324");
        assert_eq!(format_java_double(2), "9.9E-324");
        assert_eq!(format_java_double(3), "1.5E-323");
        assert_eq!(format_java_double(20), "9.9E-323");
        assert_eq!(format_java_double(21), "1.04E-322");
        assert_eq!(format_java_double(202), "1.0E-321");
        assert_eq!(format_java_double(203), "1.003E-321");
    }

    #[test]
    fn round_trip_subnormals_and_powers_of_two() {
        for bits in 1u32..=500 {
            let s = format_java_float(bits);
            let parsed: f32 = s.parse().unwrap();
            assert_eq!(
                parsed.to_bits(),
                bits,
                "float round-trip failed for {bits:#x} -> {s}"
            );
        }
        for bits in 1u64..=500 {
            let s = format_java_double(bits);
            let parsed: f64 = s.parse().unwrap();
            assert_eq!(
                parsed.to_bits(),
                bits,
                "double round-trip failed for {bits:#x} -> {s}"
            );
        }
        for exp in -149i32..=127 {
            let v = 2.0f32.powi(exp);
            let s = format_java_float(v.to_bits());
            let parsed: f32 = s.parse().unwrap();
            assert_eq!(parsed.to_bits(), v.to_bits(), "f32 2^{exp} -> {s}");
        }
        for exp in -1074i32..=1023 {
            let v = 2.0f64.powi(exp);
            let s = format_java_double(v.to_bits());
            let parsed: f64 = s.parse().unwrap();
            assert_eq!(parsed.to_bits(), v.to_bits(), "f64 2^{exp} -> {s}");
        }
    }
}
