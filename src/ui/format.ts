export function formatPrice(value: number | null): string {
	if (value === null) return "—";
	if (value < 0) {
		return "-$" + Math.abs(value).toFixed(2);
	}
	return "$" + value.toFixed(2);
}

export function formatQuantity(value: number): string {
	return value.toLocaleString();
}
