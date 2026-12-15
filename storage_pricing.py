import pandas as pd
import numpy as np
import argparse
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures


class GasStorageContractPricer:
    def __init__(self, csv_file_path):
        """
        Initialize the gas storage contract pricer with historical price data
        """
        self.data = None
        self.price_model = None
        self.poly_features = None
        self.load_and_train_model(csv_file_path)

    def load_and_train_model(self, csv_file_path):
        """
        Load historical data and train price prediction model
        """
        # Load and preprocess data
        self.data = pd.read_csv(csv_file_path)
        self.data['Dates'] = pd.to_datetime(self.data['Dates'], format='mixed')
        self.data['Prices'] = self.data['Prices'].astype(float)
        self.data = self.data.sort_values('Dates').reset_index(drop=True)

        # Create features for price prediction
        self.data['Year'] = self.data['Dates'].dt.year
        self.data['Month'] = self.data['Dates'].dt.month
        self.data['Quarter'] = self.data['Dates'].dt.quarter
        self.data['Month_Sin'] = np.sin(2 * np.pi * self.data['Month'] / 12)
        self.data['Month_Cos'] = np.cos(2 * np.pi * self.data['Month'] / 12)

        start_date = self.data['Dates'].min()
        self.data['MonthsSinceStart'] = ((self.data['Dates'] - start_date).dt.days / 30.44).round().astype(int)

        # Train price prediction model
        feature_columns = ['MonthsSinceStart', 'Month_Sin', 'Month_Cos', 'Quarter']
        X = self.data[feature_columns]
        y = self.data['Prices']

        # Use ensemble of Random Forest and Polynomial Regression
        self.price_model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.price_model.fit(X, y)

        # Also train polynomial model for comparison
        self.poly_features = PolynomialFeatures(degree=2)
        X_poly = self.poly_features.fit_transform(X)
        self.poly_model = LinearRegression()
        self.poly_model.fit(X_poly, y)

        print(f"Price model trained on {len(self.data)} historical data points")
        print(f"Data range: {self.data['Dates'].min().strftime('%B %Y')} to {self.data['Dates'].max().strftime('%B %Y')}")

    def predict_price(self, target_date):
        """
        Predict natural gas price for a given date
        """
        if isinstance(target_date, str):
            target_date = pd.to_datetime(target_date)

        # Calculate features for target date
        start_date = self.data['Dates'].min()
        months_since_start = ((target_date - start_date).days / 30.44)
        month = target_date.month
        quarter = (month - 1) // 3 + 1
        month_sin = np.sin(2 * np.pi * month / 12)
        month_cos = np.cos(2 * np.pi * month / 12)

        features = pd.DataFrame(
            [[months_since_start, month_sin, month_cos, quarter]],
            columns=self.price_model.feature_names_in_,
        )

        # Ensemble prediction
        rf_pred = self.price_model.predict(features)[0]
        poly_pred = self.poly_model.predict(self.poly_features.transform(features))[0]
        ensemble_pred = (rf_pred + poly_pred) / 2

        return max(ensemble_pred, 0.1)  # Ensure non-negative price with minimum floor

    def price_storage_contract(self,
                                injection_dates,
                                withdrawal_dates,
                                injection_prices=None,
                                withdrawal_prices=None,
                                injection_rate=1000,  # MMBtu per day
                                withdrawal_rate=1000,  # MMBtu per day
                                max_storage_volume=100000,  # MMBtu
                                storage_cost_per_mmbtu_per_month=0.05,  # $/MMBtu/month
                                contract_fee=10000,  # Fixed contract fee
                                print_details=True):
        """
        Price a natural gas storage contract with multiple injection/withdrawal cycles

        Parameters:
        -----------
        injection_dates : list of str or datetime
            Dates when gas will be injected into storage
        withdrawal_dates : list of str or datetime
            Dates when gas will be withdrawn from storage
        injection_prices : list of float, optional
            Fixed prices for injections. If None, uses predicted market prices
        withdrawal_prices : list of float, optional
            Fixed prices for withdrawals. If None, uses predicted market prices
        injection_rate : float
            Daily injection rate in MMBtu
        withdrawal_rate : float
            Daily withdrawal rate in MMBtu
        max_storage_volume : float
            Maximum storage capacity in MMBtu
        storage_cost_per_mmbtu_per_month : float
            Monthly storage cost per MMBtu
        contract_fee : float
            Fixed upfront contract fee
        print_details : bool
            Whether to print detailed cash flow analysis

        Returns:
        --------
        dict : Contract valuation results
        """

        # Convert dates to datetime objects
        injection_dates = [pd.to_datetime(d) for d in injection_dates]
        withdrawal_dates = [pd.to_datetime(d) for d in withdrawal_dates]

        # Validate inputs
        if len(injection_dates) != len(withdrawal_dates):
            raise ValueError("Number of injection dates must equal number of withdrawal dates")

        # Sort operations by date to simulate chronological execution
        all_operations = []

        for i, (inj_date, with_date) in enumerate(zip(injection_dates, withdrawal_dates)):
            if inj_date >= with_date:
                raise ValueError(f"Injection date {inj_date.date()} must be before withdrawal date {with_date.date()}")

            # Calculate injection volume (assuming injection happens over multiple days if needed)
            injection_days = max(1, min(30, max_storage_volume // injection_rate))  # Cap at 30 days
            injection_volume = min(injection_rate * injection_days, max_storage_volume)

            # Calculate withdrawal volume (should match injection volume for this cycle)
            withdrawal_days = max(1, min(30, injection_volume // withdrawal_rate))  # Cap at 30 days
            withdrawal_volume = min(withdrawal_rate * withdrawal_days, injection_volume)

            # Get prices
            if injection_prices and len(injection_prices) > i:
                inj_price = injection_prices[i]
            else:
                inj_price = self.predict_price(inj_date)

            if withdrawal_prices and len(withdrawal_prices) > i:
                with_price = withdrawal_prices[i]
            else:
                with_price = self.predict_price(with_date)

            all_operations.extend([
                {
                    'date': inj_date,
                    'type': 'injection',
                    'volume': injection_volume,
                    'price': inj_price,
                    'days': injection_days,
                    'cycle': i + 1
                },
                {
                    'date': with_date,
                    'type': 'withdrawal',
                    'volume': withdrawal_volume,
                    'price': with_price,
                    'days': withdrawal_days,
                    'cycle': i + 1
                }
            ])

        # Sort all operations by date
        all_operations.sort(key=lambda x: x['date'])

        # Calculate cash flows and storage costs
        cash_flows = []
        storage_inventory = 0
        total_injection_cost = 0
        total_withdrawal_revenue = 0
        total_storage_costs = 0

        if print_details:
            print("=== NATURAL GAS STORAGE CONTRACT ANALYSIS ===\n")
            print(f"Contract Parameters:")
            print(f"  Max Storage Volume: {max_storage_volume:,} MMBtu")
            print(f"  Injection Rate: {injection_rate:,} MMBtu/day")
            print(f"  Withdrawal Rate: {withdrawal_rate:,} MMBtu/day")
            print(f"  Storage Cost: ${storage_cost_per_mmbtu_per_month:.3f}/MMBtu/month")
            print(f"  Contract Fee: ${contract_fee:,}")
            print(f"\nCash Flow Analysis:")
            print("-" * 80)

        # Process each operation
        for i, op in enumerate(all_operations):
            if op['type'] == 'injection':
                # Buy gas and inject into storage
                cost = op['volume'] * op['price']
                storage_inventory += op['volume']
                total_injection_cost += cost

                cash_flows.append({
                    'date': op['date'],
                    'description': f"Inject {op['volume']:,.0f} MMBtu @ ${op['price']:.2f}",
                    'cash_flow': -cost,
                    'inventory': storage_inventory,
                    'cycle': op['cycle']
                })

                if print_details:
                    print(f"Cycle {op['cycle']} - {op['date'].strftime('%b %Y')}: "
                          f"INJECT {op['volume']:,.0f} MMBtu @ ${op['price']:.2f}/MMBtu = "
                          f"${cost:,.0f} cost")

            else:  # withdrawal
                # Withdraw gas and sell
                revenue = op['volume'] * op['price']
                storage_inventory -= op['volume']
                total_withdrawal_revenue += revenue

                cash_flows.append({
                    'date': op['date'],
                    'description': f"Withdraw {op['volume']:,.0f} MMBtu @ ${op['price']:.2f}",
                    'cash_flow': revenue,
                    'inventory': storage_inventory,
                    'cycle': op['cycle']
                })

                if print_details:
                    print(f"Cycle {op['cycle']} - {op['date'].strftime('%b %Y')}: "
                          f"WITHDRAW {op['volume']:,.0f} MMBtu @ ${op['price']:.2f}/MMBtu = "
                          f"${revenue:,.0f} revenue")

            # Calculate storage costs for the period
            if i < len(all_operations) - 1:
                next_date = all_operations[i + 1]['date']
                months_stored = (next_date - op['date']).days / 30.44
                period_storage_cost = storage_inventory * storage_cost_per_mmbtu_per_month * months_stored
                total_storage_costs += period_storage_cost

                if period_storage_cost > 0 and print_details:
                    print(f"    Storage cost: ${period_storage_cost:,.0f} "
                          f"({storage_inventory:,.0f} MMBtu x {months_stored:.1f} months)")

        # Calculate summary metrics
        gross_profit = total_withdrawal_revenue - total_injection_cost
        net_profit = gross_profit - total_storage_costs - contract_fee

        # Calculate spread statistics
        cycle_spreads = []
        for i in range(0, len(all_operations), 2):
            if i + 1 < len(all_operations):
                inj_op = all_operations[i]
                with_op = all_operations[i + 1]
                spread = with_op['price'] - inj_op['price']
                cycle_spreads.append(spread)

        avg_spread = np.mean(cycle_spreads) if cycle_spreads else 0

        # Print summary
        if print_details:
            print("-" * 80)
            print(f"\nContract Summary:")
            print(f"  Total Injection Cost: ${total_injection_cost:,.0f}")
            print(f"  Total Withdrawal Revenue: ${total_withdrawal_revenue:,.0f}")
            print(f"  Gross Trading Profit: ${gross_profit:,.0f}")
            print(f"  Total Storage Costs: ${total_storage_costs:,.0f}")
            print(f"  Contract Fee: ${contract_fee:,.0f}")
            print(f"  Net Contract Value: ${net_profit:,.0f}")
            print(f"\nSpread Analysis:")
            for i, spread in enumerate(cycle_spreads):
                print(f"  Cycle {i+1} Spread: ${spread:.2f}/MMBtu")
            print(f"  Average Spread: ${avg_spread:.2f}/MMBtu")

            # Risk metrics
            print(f"\nRisk Metrics:")
            total_volume = sum(op['volume'] for op in all_operations if op['type'] == 'injection')
            print(f"  Total Volume Traded: {total_volume:,.0f} MMBtu")
            print(f"  Profit per MMBtu: ${net_profit/total_volume:.2f}/MMBtu" if total_volume > 0 else "  Profit per MMBtu: N/A")
            print(f"  Storage Utilization: {max(op['inventory'] for op in cash_flows)/max_storage_volume*100:.1f}%")

        # Return comprehensive results
        return {
            'net_contract_value': round(net_profit, 2),
            'gross_trading_profit': round(gross_profit, 2),
            'total_injection_cost': round(total_injection_cost, 2),
            'total_withdrawal_revenue': round(total_withdrawal_revenue, 2),
            'total_storage_costs': round(total_storage_costs, 2),
            'contract_fee': contract_fee,
            'average_spread': round(avg_spread, 2),
            'cycle_spreads': [round(s, 2) for s in cycle_spreads],
            'total_volume_traded': sum(op['volume'] for op in all_operations if op['type'] == 'injection'),
            'number_of_cycles': len(injection_dates),
            'cash_flows': cash_flows,
            'max_inventory_used': max(cf['inventory'] for cf in cash_flows),
            'storage_utilization_pct': round(max(cf['inventory'] for cf in cash_flows) / max_storage_volume * 100, 1)
        }

    def analyze_seasonal_opportunity(self, start_year=2025, num_years=1):
        """
        Analyze potential seasonal storage opportunities based on predicted price patterns
        """
        print(f"\n=== SEASONAL STORAGE OPPORTUNITY ANALYSIS ===")
        print(f"Analysis Period: {start_year} - {start_year + num_years - 1}")

        # Generate seasonal injection/withdrawal dates
        injection_dates = []
        withdrawal_dates = []

        for year in range(start_year, start_year + num_years):
            # Typical injection season: April - October
            injection_dates.append(f"{year}-04-30")  # End of April
            # Typical withdrawal season: November - March
            withdrawal_dates.append(f"{year}-12-31")  # End of December

        # Price the seasonal contract
        seasonal_results = self.price_storage_contract(
            injection_dates=injection_dates,
            withdrawal_dates=withdrawal_dates,
            injection_rate=2000,  # Higher rate for seasonal operations
            withdrawal_rate=3000,  # Higher withdrawal rate for heating season
            max_storage_volume=200000,  # Larger storage for seasonal
            storage_cost_per_mmbtu_per_month=0.04,  # Slightly lower cost for longer-term
            contract_fee=25000,  # Higher fee for larger contract
            print_details=True
        )

        return seasonal_results


# Test the pricing model with sample scenarios
def test_pricing_model(csv_file_path):
    """
    Test the storage contract pricing model with various scenarios
    """
    print("Testing Natural Gas Storage Contract Pricing Model")
    print("=" * 60)

    # Initialize the pricer (you'll need to update the path to your CSV file)
    pricer = GasStorageContractPricer(csv_file_path)

    print("\n" + "=" * 60)
    print("TEST SCENARIO 1: Single Summer-Winter Cycle")
    print("=" * 60)

    # Test 1: Single cycle - inject in summer, withdraw in winter
    result1 = pricer.price_storage_contract(
        injection_dates=['2025-07-31'],  # Summer injection
        withdrawal_dates=['2025-12-31'],  # Winter withdrawal
        injection_rate=1500,
        withdrawal_rate=2000,
        max_storage_volume=75000,
        storage_cost_per_mmbtu_per_month=0.06,
        contract_fee=15000
    )

    print("\n" + "=" * 60)
    print("TEST SCENARIO 2: Multiple Cycles")
    print("=" * 60)

    # Test 2: Multiple cycles
    result2 = pricer.price_storage_contract(
        injection_dates=['2025-04-30', '2025-08-31'],
        withdrawal_dates=['2025-10-31', '2026-01-31'],
        injection_rate=1000,
        withdrawal_rate=1500,
        max_storage_volume=100000,
        storage_cost_per_mmbtu_per_month=0.05,
        contract_fee=20000
    )

    print("\n" + "=" * 60)
    print("TEST SCENARIO 3: Fixed Price Contract")
    print("=" * 60)

    # Test 3: Fixed prices (hedged contract)
    result3 = pricer.price_storage_contract(
        injection_dates=['2025-06-30'],
        withdrawal_dates=['2025-11-30'],
        injection_prices=[10.50],  # Fixed injection price
        withdrawal_prices=[13.00],  # Fixed withdrawal price
        injection_rate=2000,
        withdrawal_rate=2500,
        max_storage_volume=120000,
        storage_cost_per_mmbtu_per_month=0.045,
        contract_fee=12000
    )

    # Analyze seasonal opportunities
    print("\n" + "=" * 60)
    print("SEASONAL OPPORTUNITY ANALYSIS")
    print("=" * 60)
    seasonal_results = pricer.analyze_seasonal_opportunity(start_year=2025, num_years=2)

    return {
        'single_cycle': result1,
        'multiple_cycles': result2,
        'fixed_price': result3,
        'seasonal_analysis': seasonal_results
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Value four gas storage scenarios.")
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("demo_prices.csv"))
    test_pricing_model(parser.parse_args().csv)
