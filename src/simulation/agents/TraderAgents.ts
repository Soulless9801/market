import { PRICE_TICK, type NewOrderRequest, type OrderBookSnapshot } from "@/engine";
import type {
    AgentSimulatorContext, FeatureBuilder, PredictiveModel, ObservationRequirements,
} from "@/simulation";
import { SIDE_ACTIONS, FeatureManager } from "@/simulation";

export type AgentSideBias = "BUY" | "SELL" | "RANDOM";
export type AgentSide = "BUY" | "SELL" | "HOLD";
// Passive orders provide liquidity, while aggressive orders try to consume existing liquidity.
export type ExecutionStyle = "PASSIVE" | "AGGRESSIVE" | "RANDOM";
export type ExecutionBehavior = "PASSIVE" | "AGGRESSIVE";

export interface TraderAgent {
	id: string;
	readonly observation?: Readonly<ObservationRequirements>;
	readonly asynchronous?: boolean;
	step(context: AgentSimulatorContext): NewOrderRequest[] | Promise<NewOrderRequest[]>;
}

export interface MarketMakerAgentOptions {
	referencePrice: number;
	spread: number;
	quantity: number;
}

export interface RetailTraderAgentOptions {
	referencePrice: number;
	spread: number;
	quantity: number;
	seed: number;
	maxPriceOffset?: number;
	bias?: AgentSideBias;
	executionStyle?: ExecutionStyle;
}

export interface MomentumTraderAgentOptions {
	referencePrice: number;
	spread: number;
	quantity: number;
	seed: number;
	lookback?: number;
	momentumThreshold?: number;
	executionStyle?: ExecutionStyle;
	maxPriceOffset?: number;
}

export interface MeanReversionTraderAgentOptions {
	referencePrice: number;
	spread: number;
	quantity: number;
	seed: number;
	lookback?: number;
	deviationThreshold?: number;
	executionStyle?: ExecutionStyle;
	maxPriceOffset?: number;
}

export interface ImbalanceTraderAgentOptions {
	referencePrice: number;
	spread: number;
	quantity: number;
	seed: number;
	buyThreshold?: number;
	sellThreshold?: number;
	executionStyle?: ExecutionStyle;
	maxPriceOffset?: number;
}

export interface MLTraderAgentOptions extends ImbalanceTraderAgentOptions {
	model: PredictiveModel;
	featureLayout: string;
}

export class SeededRandom {
	private state: number;

	constructor(seed: number) {
		this.state = seed >>> 0;
	}

	next(): number {
		this.state = (this.state * 1664525 + 1013904223) >>> 0;
		return this.state / 0x100000000;
	}
}

export function buildDefaultAgents(seed: number, referencePrice = 100): TraderAgent[] {
	return [
		new MarketMakerAgent("mm-1", {
			referencePrice,
			spread: 2,
			quantity: 10,
		}),
		new RetailTraderAgent("retail-1", {
			referencePrice,
			spread: 2,
			quantity: 8,
			seed: seed + 1,
			maxPriceOffset: 1,
			bias: "BUY",
			executionStyle: "AGGRESSIVE",
		}),
		new RetailTraderAgent("retail-2", {
			referencePrice,
			spread: 2,
			quantity: 8,
			seed: seed + 1,
			maxPriceOffset: 1,
			bias: "BUY",
			executionStyle: "PASSIVE",
		}),
		new RetailTraderAgent("retail-3", {
			referencePrice,
			spread: 2,
			quantity: 8,
			seed: seed + 2,
			maxPriceOffset: 1,
			bias: "SELL",
			executionStyle: "PASSIVE",
		}),
		new RetailTraderAgent("retail-4", {
			referencePrice,
			spread: 2,
			quantity: 8,
			seed: seed + 2,
			maxPriceOffset: 1,
			bias: "SELL",
			executionStyle: "AGGRESSIVE",
		}),
		new RetailTraderAgent("retail-5", {
			referencePrice,
			spread: 2,
			quantity: 8,
			seed: seed + 3,
			maxPriceOffset: 1,
			bias: "RANDOM",
			executionStyle: "RANDOM",
		}),
		new RetailTraderAgent("retail-6", {
			referencePrice,
			spread: 2,
			quantity: 8,
			seed: seed + 3,
			maxPriceOffset: 1,
			bias: "RANDOM",
			executionStyle: "RANDOM",
		}),
		new RetailTraderAgent("retail-7", {
			referencePrice,
			spread: 2,
			quantity: 8,
			seed: seed + 3,
			maxPriceOffset: 1,
			bias: "RANDOM",
			executionStyle: "RANDOM",
		}),
		new MomentumTraderAgent("momentum-1", {
			referencePrice,
			spread: 2,
			quantity: 5,
			seed: seed + 4,
			lookback: 5,
			momentumThreshold: 0.5,
			executionStyle: "AGGRESSIVE",
			maxPriceOffset: 1,
		}),
		new MomentumTraderAgent("momentum-2", {
			referencePrice,
			spread: 2,
			quantity: 5,
			seed: seed + 5,
			lookback: 5,
			momentumThreshold: 0.5,
			executionStyle: "PASSIVE",
			maxPriceOffset: 1,
		}),
		new MomentumTraderAgent("momentum-3", {
			referencePrice,
			spread: 2,
			quantity: 5,
			seed: seed + 6,
			lookback: 5,
			momentumThreshold: 0.5,
			executionStyle: "RANDOM",
			maxPriceOffset: 1,
		}),
		new MeanReversionTraderAgent("mean-reversion-1", {
			referencePrice,
			spread: 2,
			quantity: 5,
			seed: seed + 7,
			lookback: 5,
			deviationThreshold: 0.5,
			executionStyle: "AGGRESSIVE",
			maxPriceOffset: 1,
		}),
		new MeanReversionTraderAgent("mean-reversion-2", {
			referencePrice,
			spread: 2,
			quantity: 5,
			seed: seed + 8,
			lookback: 5,
			deviationThreshold: 0.5,
			executionStyle: "RANDOM",
			maxPriceOffset: 1,
		}),
		new MeanReversionTraderAgent("mean-reversion-3", {
			referencePrice,
			spread: 2,
			quantity: 5,
			seed: seed + 9,
			lookback: 5,
			deviationThreshold: 0.5,
			executionStyle: "PASSIVE",
			maxPriceOffset: 1,
		}),
		new ImbalanceTraderAgent("imbalance-1", {
			referencePrice,
			spread: 2,
			quantity: 5,
			seed: seed + 10,
			buyThreshold: 0.65,
			sellThreshold: 0.35,
			executionStyle: "AGGRESSIVE",
			maxPriceOffset: 1,
		}),
		new ImbalanceTraderAgent("imbalance-2", {
			referencePrice,
			spread: 2,
			quantity: 5,
			seed: seed + 11,
			buyThreshold: 0.65,
			sellThreshold: 0.35,
			executionStyle: "PASSIVE",
			maxPriceOffset: 1,
		}),
		new ImbalanceTraderAgent("imbalance-3", {
			referencePrice,
			spread: 2,
			quantity: 5,
			seed: seed + 12,
			buyThreshold: 0.65,
			sellThreshold: 0.35,
			executionStyle: "RANDOM",
			maxPriceOffset: 1,
		}),

	];
}

export function buildRandomAgents(seed: number, referencePrice = 100, count = 10): TraderAgent[] {
	const agents: TraderAgent[] = [];
	const random = new SeededRandom(seed);
	for (let i = 0; i < count; i++) {
		const agentSpin = random.next();
		if (agentSpin < 0.2) agents.push(randomMarketMakerAgent(`mm-${i}`, seed + i, referencePrice));
		else if (agentSpin < 0.6) agents.push(randomRetailTraderAgent(`retail-${i}`, seed + i, referencePrice));
		else if (agentSpin < 0.75) agents.push(randomMomentumTraderAgent(`momentum-${i}`, seed + i, referencePrice));
		else if (agentSpin < 0.90) agents.push(randomMeanReversionTraderAgent(`mean-reversion-${i}`, seed + i, referencePrice));
		else agents.push(randomImbalanceTraderAgent(`imbalance-${i}`, seed + i, referencePrice));
	}
	return agents;
}

export const DEFAULT_POPULATION_SEED = 0;
export const SANDBOX_ML_AGENT_ID = "ml-10";

export function buildAgents(
	seed: number, referencePrice = 100,
	prediction?: Pick<MLTraderAgentOptions, "model" | "featureLayout">,
): TraderAgent[] {
	const agentCount = 10;
	// Seed zero is the sandbox's fixed population preset; other seeds retain the random mix.
	const bots: TraderAgent[] = seed === DEFAULT_POPULATION_SEED
		? buildDefaultAgents(seed, referencePrice)
		: buildRandomAgents(seed, referencePrice, agentCount);
	// Browser-only callers have no subprocess transport. Add ML only when the host
	// supplies a model binding; never silently substitute a different local model.
	if (!prediction) return bots;
	const mlAgent = new MLTraderAgent(SANDBOX_ML_AGENT_ID, {
		...prediction,
		referencePrice,
		spread: 2,
		quantity: 5,
		seed: seed + agentCount,
		maxPriceOffset: 1,
	});
	return [...bots, mlAgent];
}

export class MarketMakerAgent implements TraderAgent {
	readonly id: string;
	private readonly referencePrice: number;
	private readonly spread: number;
	private readonly quantity: number;

	constructor(id: string, options: MarketMakerAgentOptions) {
		this.id = id;
		this.referencePrice = options.referencePrice;
		this.spread = Math.max(PRICE_TICK, options.spread);
		this.quantity = Math.max(1, options.quantity);
	}

	step(context: AgentSimulatorContext): NewOrderRequest[] {
		const midPrice = context.midPrice ?? this.referencePrice;
		const halfSpread = this.spread / 2;
		const bidPrice = Math.max(PRICE_TICK, midPrice - halfSpread);
		const askPrice = midPrice + halfSpread;

		return [
			{
				participantId: this.id,
				side: "BUY",
				type: "LIMIT",
				quantity: this.quantity,
				price: bidPrice,
			},
			{
				participantId: this.id,
				side: "SELL",
				type: "LIMIT",
				quantity: this.quantity,
				price: askPrice,
			},
		];
	}
}

export function randomMarketMakerAgent(id: string, seed: number, referencePrice = 100): MarketMakerAgent {
	const random = new SeededRandom(seed);
	return new MarketMakerAgent(id, {
		referencePrice,
		spread: random.next() * 2 + 1,
		quantity: Math.floor(random.next() * 10) + 1,
	});
}

export class RetailTraderAgent implements TraderAgent {
	readonly id: string;
	private readonly referencePrice: number;
	private readonly spread: number;
	private readonly quantity: number;
	private readonly maxPriceOffset: number;
	private readonly bias: AgentSideBias;
	private readonly executionStyle: ExecutionStyle;
	private readonly random: SeededRandom;

	constructor(id: string, options: RetailTraderAgentOptions) {
		this.id = id;
		this.referencePrice = options.referencePrice;
		this.spread = Math.max(PRICE_TICK, options.spread);
		this.quantity = Math.max(1, options.quantity);
		this.maxPriceOffset = Math.max(0, options.maxPriceOffset ?? 1);
		this.bias = options.bias ?? "RANDOM";
		this.executionStyle = options.executionStyle ?? "RANDOM";
		this.random = new SeededRandom(options.seed);
	}

	step(context: AgentSimulatorContext): NewOrderRequest[] {
		const midPrice = context.midPrice ?? this.referencePrice;
		const side = this.resolveSide();
		if (side === "HOLD") return [];
		const executionStyle = this.resolveExecutionStyle();
		const price = this.calculateOrderPrice(side, executionStyle, midPrice, context.orderBook);
		const quantity = Math.max(1, Math.round(this.quantity + this.random.next() * 3));

		return [
			{
				participantId: this.id,
				side,
				type: "LIMIT",
				quantity,
				price,
			},
		];
	}

	private resolveSide(): AgentSide {
		if (this.bias === "BUY" || this.bias === "SELL") {
			return this.bias;
		}
		return this.random.next() < 0.5 ? "BUY" : "SELL";
	}

	private resolveExecutionStyle(): ExecutionBehavior {
		if (this.executionStyle !== "RANDOM") return this.executionStyle;
		return this.random.next() < 0.5 ? "PASSIVE" : "AGGRESSIVE";
	}

	private calculateOrderPrice(side: AgentSide, executionStyle: ExecutionBehavior, midPrice: number, snapshot: OrderBookSnapshot): number {
		const bestBid = snapshot.bids[0]?.price;
		const bestAsk = snapshot.asks[0]?.price;
		const halfSpread = this.spread / 2;
		const priceOffset = this.random.next() * this.maxPriceOffset;

		if (side === "BUY") {
			if (executionStyle === "PASSIVE") {
				if (bestBid !== undefined) { // passive buy below best bid
					return Math.max(PRICE_TICK, bestBid - priceOffset);
				}
				return Math.max(PRICE_TICK, midPrice - halfSpread - priceOffset);
			}

			if (bestAsk !== undefined) { // aggressive buy at best ask
				return bestAsk;
			}
			return Math.max(PRICE_TICK, midPrice + halfSpread + priceOffset);
		}

		if (executionStyle === "PASSIVE") {
			if (bestAsk !== undefined) { // passive ask above best ask
				return Math.max(PRICE_TICK, bestAsk + priceOffset);
			}
			return Math.max(PRICE_TICK, midPrice + halfSpread + priceOffset);
		}

		if (bestBid !== undefined) { // aggressive sell at best bid
			return bestBid;
		}
		return Math.max(PRICE_TICK, midPrice - halfSpread - priceOffset);
	}
}

export function randomRetailTraderAgent(id: string, seed: number, referencePrice = 100): RetailTraderAgent {
	const random = new SeededRandom(seed);
	return new RetailTraderAgent(id, {
		referencePrice,
		bias: "RANDOM",
		executionStyle: "AGGRESSIVE",
		spread: random.next() * 2 + 1,
		quantity: Math.floor(random.next() * 10) + 1,
		maxPriceOffset: random.next() * 1 + 0.5,
		seed,
	});
}

export class MomentumTraderAgent implements TraderAgent {
	readonly id: string;

	// private readonly referencePrice: number;
	private readonly spread: number;
	private readonly quantity: number;
	private readonly lookback: number;
	private readonly momentumThreshold: number;
	private readonly executionStyle: ExecutionStyle;
	private readonly maxPriceOffset: number;
	private readonly random: SeededRandom;

	constructor(
		id: string,
		options: MomentumTraderAgentOptions,
	) {
		this.id = id;
		// this.referencePrice = options.referencePrice;
		this.spread = Math.max(PRICE_TICK, options.spread);
		this.quantity = Math.max(1, options.quantity);
		this.lookback = Math.max(1, options.lookback ?? 5);
		this.momentumThreshold =
			Math.max(0, options.momentumThreshold ?? 0);
		this.executionStyle =
			options.executionStyle ?? "AGGRESSIVE";
		this.maxPriceOffset =
			Math.max(0, options.maxPriceOffset ?? 1);

		this.random = new SeededRandom(options.seed);
	}

	step(context: AgentSimulatorContext): NewOrderRequest[] {
		const side = this.resolveSide(context);
		if (side === "HOLD") return [];
		const price = this.calculateOrderPrice(
			side,
			context,
		);

		const quantity = Math.max(
			1,
			Math.round(
				this.quantity +
					this.random.next() * 3,
			),
		);

		return [
			{
				participantId: this.id,
				side,
				type: "LIMIT",
				quantity,
				price,
			},
		];
	}

	private resolveSide(
		context: AgentSimulatorContext,
	): AgentSide {
		const history = context.recentMidPriceSeries;

		if (history.length < 2) {
			return "BUY";
		}

		const lookbackStart = Math.max(
			0,
			history.length - this.lookback,
		);

		const reference =
			history[lookbackStart];

		const momentum =
			context.midPrice - reference;

		if (momentum > this.momentumThreshold) {
			return "BUY";
		}

		if (momentum < -this.momentumThreshold) {
			return "SELL";
		}

		return this.random.next() < 0.5
			? "BUY"
			: "SELL";
	}

	private calculateOrderPrice(
		side: AgentSide,
		context: AgentSimulatorContext,
	): number {
		const bestBid =
			context.orderBook.bids[0]?.price;

		const bestAsk =
			context.orderBook.asks[0]?.price;

		const offset =
			this.random.next() *
			this.maxPriceOffset;

		if (this.executionStyle === "PASSIVE") {
			if (side === "BUY") {
				return Math.max(
					PRICE_TICK,
					(bestBid ??
						context.midPrice -
							this.spread / 2) -
						offset,
				);
			}

			return Math.max(
				PRICE_TICK,
				(bestAsk ??
					context.midPrice +
						this.spread / 2) +
					offset,
			);
		}

		if (side === "BUY") {
			return (
				bestAsk ??
				context.midPrice +
					this.spread / 2 +
					offset
			);
		}

		return Math.max(
			PRICE_TICK,
			bestBid ??
				context.midPrice -
					this.spread / 2 -
					offset,
		);
	}
}

export function randomMomentumTraderAgent(id: string, seed: number, referencePrice = 100): MomentumTraderAgent {
	const random = new SeededRandom(seed);
	return new MomentumTraderAgent(id, {
		referencePrice,
		spread: random.next() * 2 + 1,
		quantity: Math.floor(random.next() * 10) + 1,
		lookback: 10,
		momentumThreshold: random.next() * 1 + 0.5,
		executionStyle: random.next() < 0.5 ? "AGGRESSIVE" : "PASSIVE",
		maxPriceOffset: random.next() * 1 + 0.5,
		seed: seed,
	});
}

export class MeanReversionTraderAgent
	implements TraderAgent
{
	readonly id: string;

	// private readonly referencePrice: number;
	private readonly spread: number;
	private readonly quantity: number;
	private readonly lookback: number;
	private readonly deviationThreshold: number;
	private readonly executionStyle: ExecutionStyle;
	private readonly maxPriceOffset: number;
	private readonly random: SeededRandom;

	constructor(
		id: string,
		options: MeanReversionTraderAgentOptions,
	) {
		this.id = id;
		// this.referencePrice = options.referencePrice;
		this.spread = Math.max(PRICE_TICK, options.spread);
		this.quantity = Math.max(1, options.quantity);
		this.lookback = Math.max(1, options.lookback ?? 5);
		this.deviationThreshold =
			Math.max(
				0,
				options.deviationThreshold ?? 0.5,
			);

		this.executionStyle =
			options.executionStyle ?? "PASSIVE";

		this.maxPriceOffset =
			Math.max(
				0,
				options.maxPriceOffset ?? 1,
			);

		this.random = new SeededRandom(options.seed);
	}

	step(
		context: AgentSimulatorContext,
	): NewOrderRequest[] {
		const side = this.resolveSide(context);
		if (side === "HOLD") return [];
		const price =
			this.calculateOrderPrice(
				side,
				context,
			);

		const quantity = Math.max(
			1,
			Math.round(
				this.quantity +
					this.random.next() * 3,
			),
		);

		return [
			{
				participantId: this.id,
				side,
				type: "LIMIT",
				quantity,
				price,
			},
		];
	}

	private resolveSide(
		context: AgentSimulatorContext,
	): AgentSide {
		const history =
			context.recentMidPriceSeries;

		if (history.length === 0) {
			return "BUY";
		}

		const window = history.slice(-this.lookback);

		const mean =
			window.reduce((sum, price) => sum + price, 0) /
			window.length;

		const deviation = context.midPrice - mean;

		if (
			deviation >
			this.deviationThreshold
		) {
			return "SELL";
		}

		if (
			deviation <
			-this.deviationThreshold
		) {
			return "BUY";
		}

		return this.random.next() < 0.5
			? "BUY"
			: "SELL";
	}

	private calculateOrderPrice(
		side: AgentSide,
		context: AgentSimulatorContext,
	): number {
		const bestBid =
			context.orderBook.bids[0]?.price;

		const bestAsk =
			context.orderBook.asks[0]?.price;

		const offset =
			this.random.next() *
			this.maxPriceOffset;

		if (
			this.executionStyle ===
			"PASSIVE"
		) {
			if (side === "BUY") {
				return Math.max(
					PRICE_TICK,
					(bestBid ??
						context.midPrice -
							this.spread / 2) -
						offset,
				);
			}

			return Math.max(
				PRICE_TICK,
				(bestAsk ??
					context.midPrice +
						this.spread / 2) +
					offset,
			);
		}

		if (side === "BUY") {
			return (
				bestAsk ??
				context.midPrice +
					this.spread / 2 +
					offset
			);
		}

		return Math.max(
			PRICE_TICK,
			bestBid ??
				context.midPrice -
					this.spread / 2 -
					offset,
		);
	}
}

export function randomMeanReversionTraderAgent(id: string, seed: number, referencePrice = 100): MeanReversionTraderAgent {
	const random = new SeededRandom(seed);
	return new MeanReversionTraderAgent(id, {
		referencePrice,
		spread: random.next() * 2 + 1,
		quantity: Math.floor(random.next() * 10) + 1,
		lookback: 10,
		deviationThreshold: random.next() * 1 + 0.5,
		executionStyle: random.next() < 0.5 ? "PASSIVE" : "AGGRESSIVE",
		maxPriceOffset: random.next() * 1 + 0.5,
		seed,
	});
}

export class ImbalanceTraderAgent
	implements TraderAgent
{
	readonly id: string;

	// private readonly referencePrice: number;
	private readonly spread: number;
	private readonly quantity: number;
	private readonly buyThreshold: number;
	private readonly sellThreshold: number;
	private readonly executionStyle: ExecutionStyle;
	private readonly maxPriceOffset: number;
	private readonly random: SeededRandom;

	constructor(
		id: string,
		options: ImbalanceTraderAgentOptions,
	) {
		this.id = id;
		// this.referencePrice =
		// 	options.referencePrice;

		this.spread =
			Math.max(PRICE_TICK, options.spread);

		this.quantity =
			Math.max(1, options.quantity);

		this.buyThreshold =
			options.buyThreshold ?? 0.65;

		this.sellThreshold =
			options.sellThreshold ?? 0.35;

		this.executionStyle =
			options.executionStyle ?? "AGGRESSIVE";

		this.maxPriceOffset =
			Math.max(0, options.maxPriceOffset ?? 1);

		this.random =
			new SeededRandom(options.seed);
	}

	step(
		context: AgentSimulatorContext,
	): NewOrderRequest[] {
		const imbalance =
			context.orderImbalance
				.imbalance;

		let side: AgentSide;

		if (imbalance >= this.buyThreshold) {
			side = "BUY";
		} else if (
			imbalance <= this.sellThreshold
		) {
			side = "SELL";
		} else {
			side =
				this.random.next() < 0.5
					? "BUY"
					: "SELL";
		}

		const price =
			this.calculateOrderPrice(
				side,
				context,
			);

		const quantity = Math.max(
			1,
			Math.round(
				this.quantity +
					this.random.next() * 3,
			),
		);

		return [
			{
				participantId: this.id,
				side,
				type: "LIMIT",
				quantity,
				price,
			},
		];
	}

	private calculateOrderPrice(
		side: AgentSide,
		context: AgentSimulatorContext,
	): number {
		const bestBid =
			context.orderBook.bids[0]?.price;

		const bestAsk =
			context.orderBook.asks[0]?.price;

		const offset =
			this.random.next() *
			this.maxPriceOffset;

		if (
			this.executionStyle ===
			"PASSIVE"
		) {
			if (side === "BUY") {
				return Math.max(
					PRICE_TICK,
					(bestBid ??
						context.midPrice -
							this.spread / 2) -
						offset,
				);
			}

			return Math.max(
				PRICE_TICK,
				(bestAsk ??
					context.midPrice +
						this.spread / 2) +
					offset,
			);
		}

		if (side === "BUY") {
			return (
				bestAsk ??
				context.midPrice +
					this.spread / 2 +
					offset
			);
		}

		return Math.max(
			PRICE_TICK,
			bestBid ??
				context.midPrice -
					this.spread / 2 -
					offset,
		);
	}
}

export function randomImbalanceTraderAgent(id: string, seed: number, referencePrice = 100): ImbalanceTraderAgent {
	const random = new SeededRandom(seed);
	return new ImbalanceTraderAgent(id, {
		referencePrice,
		spread: random.next() * 2 + 1,
		quantity: Math.floor(random.next() * 10) + 1,
		buyThreshold: random.next() * 0.2 + 0.6, // between 0.6 and 0.9
		sellThreshold: random.next() * 0.2 + 0.2, // between 0.1 and 0.4
		executionStyle: random.next() < 0.5 ? "AGGRESSIVE" : "PASSIVE",
		maxPriceOffset: random.next() * 1 + 0.5,
		seed,
	});
}

/** Turns public observations into orders without knowing the model's architecture or transport. */
export class MLTraderAgent implements TraderAgent {
	readonly id: string;
	readonly asynchronous = true;
	readonly observation: Readonly<ObservationRequirements>;
	private readonly minimumWarmupSteps: number;
	private readonly spread: number;
	private readonly quantity: number;
	private readonly executionStyle: ExecutionStyle;
	private readonly maxPriceOffset: number;
	private readonly random: SeededRandom;

	private readonly featureBuilder: FeatureBuilder;
	private readonly model: PredictiveModel;

	constructor(id: string, options: MLTraderAgentOptions) {
		this.id = id;
		this.spread = Math.max(PRICE_TICK, options.spread);
		this.quantity = Math.max(1, options.quantity);
		this.executionStyle = options.executionStyle ?? "AGGRESSIVE";
		this.maxPriceOffset = Math.max(0, options.maxPriceOffset ?? 1);
		this.random = new SeededRandom(options.seed);
		const definition = FeatureManager.describe(options.featureLayout);
		this.observation = definition;
		this.minimumWarmupSteps = definition.minimumWarmupSteps;
		this.featureBuilder = FeatureManager.create(options.featureLayout);
		this.model = options.model;
	}

	async step(context: AgentSimulatorContext): Promise<NewOrderRequest[]> {
		// Features use the completed observation step, exactly like the training dataset.
		const observationClock = context.observationClock ?? context.clock;
		if (observationClock < this.minimumWarmupSteps) return [];
		// Explicit public allowlist: even a third-party builder never receives portfolio data.
		const { midPrice, referencePrice, spread, orderBook, recentTrades,
			recentMidPriceSeries, orderImbalance } = context;
		const input = this.featureBuilder.build(structuredClone({
			clock: observationClock, midPrice, referencePrice, spread, orderBook, recentTrades,
			recentMidPriceSeries, orderImbalance,
		}));
		if (input.length !== this.featureBuilder.featureCount || !Array.from(input).every(value => typeof value === "number" && Number.isFinite(value))) {
			throw new Error("Feature builder returned invalid input");
		}
		const output = await this.model.predict(input);
		// Reject invalid scores before drawing randomness or constructing an order.
		// Argmax consumes logits directly; ties retain the schema's first action.
		if (!Array.isArray(output) || output.length !== SIDE_ACTIONS.length ||
			!Array.from(output).every(value => typeof value === "number" && Number.isFinite(value))) {
			throw new Error("Side model must return one finite score per action");
		}
		const side = SIDE_ACTIONS[output.indexOf(Math.max(...output))];
		if (side === "HOLD") return [];
		const price = this.calculateOrderPrice(side, context);
		const quantity = Math.max(1, Math.round(this.quantity + this.random.next() * 3));
		return [{ participantId: this.id, side, type: "LIMIT", quantity, price }];
	}

	private calculateOrderPrice(
		side: AgentSide,
		context: AgentSimulatorContext,
	): number {
		const bestBid = context.orderBook.bids[0]?.price;
		const bestAsk = context.orderBook.asks[0]?.price;
		const offset = this.random.next() * this.maxPriceOffset;

		if (this.executionStyle === "PASSIVE") {
			if (side === "BUY") {
				return Math.max(
					PRICE_TICK,
					(bestBid ??
						context.midPrice -
							this.spread / 2) -
						offset,
				);
			}
			return Math.max(
				PRICE_TICK,
				(bestAsk ??
					context.midPrice + this.spread / 2) +
					offset,
			);
		}

		if (side === "BUY") {
			return (
				bestAsk ??
				context.midPrice + this.spread / 2 + offset
			);
		}

		return Math.max(
			PRICE_TICK,
			bestBid ?? context.midPrice - this.spread / 2 - offset,
		);
	}
}
