/**
 * Tabacchi volume evaluation using configured, species-linked coefficients.
 *
 * Used by Campionamenti and Piano di taglio entry forms for the
 * live V/m preview line and by Ipso session summaries. Callers supply
 * the database coefficients by species ID;
 * the browser carries no independent species/default-coefficient catalogue.
 *
 *     if len(b) == 2:  V_dm3 = b[0] + b[1] * D²h
 *     if len(b) == 3:  V_dm3 = b[0] + b[1] * D²h + b[2] * D
 *     V_m3 = V_dm3 / 1000
 *
 * D in cm, h in m.
 */

/** Current settings supply coefficients by species ID; labels never select them. */
export function volumeFromCoefficientsM3(dCm, hM, b) {
  const dm3 = volumeDm3(dCm, hM, b);
  return dm3 == null ? null : dm3 / 1000;
}

/** Match Abies' per-tree Decimal(float dm³) → four-decimal m³ storage. */
export function storedVolumeFromCoefficientsM3(dCm, hM, b) {
  const dm3 = volumeDm3(dCm, hM, b);
  if (dm3 == null || !Number.isFinite(dm3)) return null;
  // Round the exact binary value to 0.1 dm³, with ties to even. Multiplying
  // floats and using Math.round would lose the side of a decimal midpoint
  // (e.g. 0.15 dm³) and uses a different rule for exact ties (e.g. 1.25 dm³).
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, dm3);
  const bits = view.getBigUint64(0);
  const biasedExponent = Number((bits >> 52n) & 2047n);
  const mantissa = (bits & ((1n << 52n) - 1n)) | (biasedExponent ? 1n << 52n : 0n);
  const exponent = biasedExponent ? biasedExponent - 1075 : -1074;
  const numerator = mantissa * 10n * (exponent > 0 ? 1n << BigInt(exponent) : 1n);
  const denominator = exponent < 0 ? 1n << BigInt(-exponent) : 1n;
  let rounded = numerator / denominator;
  const remainder = numerator % denominator;
  if (remainder * 2n > denominator ||
      (remainder * 2n === denominator && rounded % 2n !== 0n)) rounded += 1n;
  const result = Number(rounded) / 10000;
  return Number.isFinite(result) ? result : null;
}

function volumeDm3(dCm, hM, b) {
  if (!Array.isArray(b) || ![2, 3].includes(b.length) || !b.every(Number.isFinite)) return null;
  const d = Number(dCm);
  const h = Number(hM);
  if (!Number.isFinite(d) || !Number.isFinite(h) || d <= 0 || h <= 0) return null;
  const d2h = d * d * h;
  const vDm3 = b.length === 2
    ? b[0] + b[1] * d2h
    : b[0] + b[1] * d2h + b[2] * d;
  // Small trees can fall below the fitted intercept: their harvestable
  // volume is zero, not negative. Do not floor small positive estimates.
  return Math.max(0, vDm3);
}

/**
 * mass m (quintals) = volume m³ × species.density (q/m³).
 *
 * @param {number} vM3
 * @param {number} densityQPerM3
 * @returns {number|null}
 */
export function massQ(vM3, densityQPerM3) {
  if (vM3 == null || densityQPerM3 == null) return null;
  if (!Number.isFinite(vM3) || !Number.isFinite(densityQPerM3)) return null;
  return vM3 * densityQPerM3;
}
