import { describe, expect, it } from "vitest";
import { formatPrice } from "@/ui/format";

describe("formatPrice", () => {
	it("formats a positive value with a dollar sign and two decimal places", () => {
		expect(formatPrice(100)).toBe("$100.00");
	});

	it("formats zero as $0.00", () => {
		expect(formatPrice(0)).toBe("$0.00");
	});

	it("formats a null value as an em dash", () => {
		expect(formatPrice(null)).toBe("\u2014");
	});

	it("formats a negative value with the minus sign before the dollar sign", () => {
		expect(formatPrice(-50.5)).toBe("-$50.50");
	});

	it("formats a small negative value with the minus sign before the dollar sign", () => {
		expect(formatPrice(-0.01)).toBe("-$0.01");
	});
});
