import warnings
# Suppress deprecation warnings from internal library calls to keep output clean
warnings.filterwarnings("ignore", category=DeprecationWarning)

#9. ASSOCIATION RULE MINING – MARKET BASKET ANALYSIS (APRIORI)
#Aim: Discover product associations from transaction data using support, confidence and lift.
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

transactions = [
    ["Milk", "Bread"],
    ["Milk", "Bread", "Butter"],
    ["Bread", "Butter"],
    ["Milk", "Bread"],
    ["Milk", "Butter"],
    ["Bread", "Butter"],
    ["Milk", "Bread", "Butter"]
]

# Convert transactions into one-hot encoded data
te = TransactionEncoder()
encoded = te.fit(transactions).transform(transactions)
df = pd.DataFrame(encoded, columns=te.columns_)

print("Transaction Data:")
print(df)

# Frequent itemsets
frequent_items = apriori(df, min_support=0.4, use_colnames=True)

print("\nFrequent Itemsets:")
print(frequent_items)

# Association rules
rules = association_rules(frequent_items, metric="confidence", min_threshold=0.6)

print("\nAssociation Rules:")
print(rules[["antecedents", "consequents", "support", "confidence", "lift"]])
