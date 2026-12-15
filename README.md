# Natural Gas Storage Contract Pricing

A Python case study based on the J.P. Morgan Quantitative Research job simulation on Forage. It estimates the undiscounted profit of a specified gas storage schedule from purchase costs, sale proceeds, inventory holding charges, and a fixed contract fee. Where prices are unspecified, it averages a random forest and a quadratic regression fitted to monthly prices.

## Run

```bash
python -m pip install -r requirements.txt
python storage_pricing.py
python storage_pricing.py /path/to/prices.csv
```

The default input is a synthetic series. A custom CSV should contain monthly `Dates` and `Prices` columns, with prices in dollars per MMBtu. The original exercise data is excluded.

The script runs four examples, including overlapping cycles and a fixed-price contract. In the fixed-price example, buying and selling 60,000 MMBtu at $10.50 and $13.00 per MMBtu gives $150,000 before costs and about $124,429 after storage and fees.

## Limitations

The script values a supplied schedule. It does not optimize operations, discount cash flows, or estimate price uncertainty. Overlapping operations can exceed capacity, and reported spreads can be mispaired when cycles overlap. Unsold inventory receives no terminal value.
