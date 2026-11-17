import { describe, expect, it } from "vitest";

import { Exchange, PRICE_TICK } from "@/engine";
import {
	ImbalanceTraderAgent,
	MarketMakerAgent,
	MeanReversionTraderAgent,
	MLTraderAgent,
	MomentumTraderAgent,
	RetailTraderAgent,
	SIDE_ACTIONS,
	Simulator,
} from "@/simulation";
import type { AgentSimulatorContext, TraderAgent } from "@/simulation";

// The exchange accepts any positive limit price, so a market can trade below one
// dollar. Agents keep their computed prices positive without moving valid ones.
const bestBid = 0.49;
const bestAsk = 0.51;
// Twenty prices: the window every feature layout reads.
const rising = Array.from({ length: 20 }, (_, index) => 0.31 + index * 0.01);
const falling = [...rising].reverse().map(price => price + 0.19);

function subDollarContext(clock: number, midSeries: number[]): AgentSimulatorContext {
	return {
		clock,
		observationClock: clock,
		midPrice: 0.5,
		referencePrice: 0.5,
		spread: bestAsk - bestBid,
		orderBook: {
			bids: [{ price: bestBid, quantity: 8, orderCount: 1 }],
			asks: [{ price: bestAsk, quantity: 8, orderCount: 1 }],
		},
		recentTrades: [],
		recentMidPriceSeries: midSeries,
		orderImbalance: { bidVolume: 8, askVolume: 8, imbalance: 0.5, bidPercent: 50, askPercent: 50 },
		portfolio: {
			participantId: "agent", ordersSubmitted: 0, cash: 100_000, inventory: 0,
			marketValue: 0, equity: 100_000, midPrice: 0.5, pnl: 0,
		},
	} as AgentSimulatorContext;
}

const shared = { referencePrice: 0.5, spread: 0.02, quantity: 1, executionStyle: "PASSIVE" as const, maxPriceOffset: 0.1 };

function model(side: "BUY" | "SELL") {
	return { predict: async () => SIDE_ACTIONS.map(action => (action === side ? 1 : 0)) };
}

const agents: Array<[string, (seed: number) => TraderAgent]> = [
	["retail", seed => new RetailTraderAgent("agent", { ...shared, seed, bias: "RANDOM" })],
	["momentum", seed => new MomentumTraderAgent("agent", { ...shared, seed, lookback: 3, momentumThreshold: 0 })],
	["mean reversion", seed => new MeanReversionTraderAgent("agent", { ...shared, seed, lookback: 3, deviationThreshold: 0 })],
	["imbalance", seed => new ImbalanceTraderAgent("agent", { ...shared, seed })],
	["ML buy", seed => new MLTraderAgent("agent", { ...shared, seed, model: model("BUY"), featureLayout: "mlp" })],
	["ML sell", seed => new MLTraderAgent("agent", { ...shared, seed, model: model("SELL"), featureLayout: "mlp" })],
];

describe("passive orders in a sub-dollar market", () => {
	it.each(agents)("%s agent rests on its own side of the book", async (_name, make) => {
		const orders = [];
		for (let seed = 1; seed <= 20; seed += 1) {
			const agent = make(seed);
			for (const series of [rising, falling]) {
				orders.push(...(await agent.step(subDollarContext(50, series))));
			}
		}
		expect(orders.length).toBeGreaterThan(0);
		for (const order of orders) {
			if (order.type !== "LIMIT") continue;
			expect(order.price).toBeGreaterThanOrEqual(PRICE_TICK);
			if (order.side === "BUY") expect(order.price).toBeLessThanOrEqual(bestBid);
			else expect(order.price).toBeGreaterThanOrEqual(bestAsk);
		}
	});

	it("keeps a passive retail buy resting through the exchange", () => {
		const exchange = new Exchange();
		exchange.submitOrder({ participantId: "maker", side: "BUY", type: "LIMIT", price: bestBid, quantity: 8 });
		exchange.submitOrder({ participantId: "maker", side: "SELL", type: "LIMIT", price: bestAsk, quantity: 8 });
		const agent = new RetailTraderAgent("retail", { ...shared, seed: 7, bias: "BUY", maxPriceOffset: 0 });
		const simulator = new Simulator({ exchange, agents: [{ id: "maker", step: () => [] }, agent], referencePrice: 0.5 });
		const result = simulator.runStep();
		expect(result.reports[0].trades).toHaveLength(0);
		expect(result.reports[0].status).toBe("RESTING");
	});

	it("market maker quotes a positive bid below its ask", () => {
		const agent = new MarketMakerAgent("maker", { referencePrice: 0.05, spread: 0.02, quantity: 1 });
		const orders = agent.step(subDollarContext(1, []));
		const bid = orders.find(order => order.side === "BUY");
		const ask = orders.find(order => order.side === "SELL");
		expect(bid?.type === "LIMIT" && bid.price).toBeGreaterThanOrEqual(PRICE_TICK);
		expect(bid?.type === "LIMIT" && ask?.type === "LIMIT" && bid.price < ask.price).toBe(true);
	});
});
