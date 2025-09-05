# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Task 1: Data Loading and Cleaning
print("="*50)
print("TASK 1: DATA LOADING AND CLEANING")
print("="*50)

try:
    # Load the Iris dataset
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    print("Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    
    # Display first few rows
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # Explore structure
    print("\nDataset information:")
    print(df.info())
    
    print("\nData types:")
    print(df.dtypes)
    
    # Check for missing values
    print("\nMissing values:")
    missing_values = df.isnull().sum()
    print(missing_values)
    
    # Clean dataset (though Iris dataset typically has no missing values)
    if df.isnull().sum().sum() > 0:
        print("\nCleaning missing values...")
        # Fill numerical columns with mean and categorical with mode
        for col in df.columns:
            if df[col].dtype in ['int64', 'float64']:
                df[col].fillna(df[col].mean(), inplace=True)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)
        print("Missing values cleaned!")
    else:
        print("\nNo missing values found. Dataset is clean.")
        
except Exception as e:
    print(f"An error occurred: {e}")
    exit()

# Task 2: Basic Data Analysis
print("\n" + "="*50)
print("TASK 2: BASIC DATA ANALYSIS")
print("="*50)

# Compute basic statistics
print("Basic statistics of numerical columns:")
print(df.describe())

# Additional statistics
print("\nAdditional statistics:")
numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    if col != 'species':  # Skip the encoded species column
        print(f"\n{col}:")
        print(f"  Mean: {df[col].mean():.2f}")
        print(f"  Median: {df[col].median():.2f}")
        print(f"  Standard Deviation: {df[col].std():.2f}")
        print(f"  Range: {df[col].min():.2f} - {df[col].max():.2f}")

# Perform grouping on categorical column
print("\n" + "-"*30)
print("Grouping by species and computing means:")
print("-"*30)

# Mean of sepal length for each species
grouped_sepal_length = df.groupby('species')['sepal length (cm)'].mean()
print("\nMean sepal length by species:")
print(grouped_sepal_length)

# Mean of petal length for each species
grouped_petal_length = df.groupby('species')['petal length (cm)'].mean()
print("\nMean petal length by species:")
print(grouped_petal_length)

# Mean of all numerical features for each species
print("\nMean of all features by species:")
print(df.groupby('species').mean())

# Identify patterns and interesting findings
print("\n" + "-"*30)
print("INTERESTING FINDINGS:")
print("-"*30)
print("1. Setosa species has the smallest petal measurements compared to others.")
print("2. Virginica species has the largest sepal and petal measurements on average.")
print("3. Versicolor falls in between setosa and virginica in most measurements.")
print("4. The data shows clear separation between species based on petal measurements.")

# Task 3: Data Visualization
print("\n" + "="*50)
print("TASK 3: DATA VISUALIZATION")
print("="*50)

# Create a 2x2 grid of subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis - Comprehensive Visualizations', fontsize=16, fontweight='bold')

# 1. Line Chart - Trends across observations (using index as pseudo-time)
axes[0, 0].plot(df.index, df['sepal length (cm)'], label='Sepal Length', color='blue', linewidth=2)
axes[0, 0].plot(df.index, df['petal length (cm)'], label='Petal Length', color='red', linewidth=2)
axes[0, 0].set_xlabel('Observation Index', fontweight='bold')
axes[0, 0].set_ylabel('Length (cm)', fontweight='bold')
axes[0, 0].set_title('Trend of Measurements across Observations', fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Bar Chart - Comparison across categories
species_means = df.groupby('species').mean()
x_pos = np.arange(len(species_means.index))
width = 0.35

axes[0, 1].bar(x_pos - width/2, species_means['sepal length (cm)'], width, 
               label='Sepal Length', alpha=0.8, color='lightblue')
axes[0, 1].bar(x_pos + width/2, species_means['petal length (cm)'], width, 
               label='Petal Length', alpha=0.8, color='lightcoral')
axes[0, 1].set_xlabel('Species', fontweight='bold')
axes[0, 1].set_ylabel('Mean Length (cm)', fontweight='bold')
axes[0, 1].set_title('Average Sepal and Petal Length by Species', fontweight='bold')
axes[0, 1].set_xticks(x_pos)
axes[0, 1].set_xticklabels(species_means.index)
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. Histogram - Distribution of numerical data
axes[1, 0].hist([df[df['species'] == 'setosa']['petal length (cm)'],
                 df[df['species'] == 'versicolor']['petal length (cm)'],
                 df[df['species'] == 'virginica']['petal length (cm)']],
                bins=15, alpha=0.7, label=['Setosa', 'Versicolor', 'Virginica'],
                color=['red', 'green', 'blue'], edgecolor='black')
axes[1, 0].set_xlabel('Petal Length (cm)', fontweight='bold')
axes[1, 0].set_ylabel('Frequency', fontweight='bold')
axes[1, 0].set_title('Distribution of Petal Length by Species', fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 4. Scatter Plot - Relationship between two numerical columns
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species, color in colors.items():
    subset = df[df['species'] == species]
    axes[1, 1].scatter(subset['sepal length (cm)'], subset['petal length (cm)'], 
                      label=species, alpha=0.7, c=color, s=50)
axes[1, 1].set_xlabel('Sepal Length (cm)', fontweight='bold')
axes[1, 1].set_ylabel('Petal Length (cm)', fontweight='bold')
axes[1, 1].set_title('Sepal Length vs. Petal Length by Species', fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

# Adjust layout
plt.tight_layout()
plt.subplots_adjust(top=0.93)
plt.show()

# Additional individual plots for better clarity
print("\nGenerating additional individual plots...")

# Individual Line Plot
plt.figure(figsize=(10, 6))
for species in df['species'].unique():
    subset = df[df['species'] == species]
    plt.plot(subset.index, subset['sepal width (cm)'], 
             label=f'{species} Sepal Width', linewidth=2)
plt.xlabel('Observation Index', fontweight='bold')
plt.ylabel('Sepal Width (cm)', fontweight='bold')
plt.title('Sepal Width Trends by Species across Observations', fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8, 6))
numeric_df = df.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            square=True, fmt='.2f', cbar_kws={'label': 'Correlation Coefficient'})
plt.title('Correlation Matrix of Numerical Features', fontweight='bold')
plt.tight_layout()
plt.show()

print("\n" + "="*50)
print("ANALYSIS COMPLETE!")
print("="*50)
print("Key Insights from Visualizations:")
print("1. Clear separation between species in scatter plot suggests good classifiability.")
print("2. Setosa has distinctly smaller petals than other species.")
print("3. Virginica shows the largest measurements across most features.")
print("4. Strong positive correlation between petal length and petal width.")
print("5. Distributions show minimal overlap between species for petal measurements.")