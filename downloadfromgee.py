import os
import ee
import pandas as pd
import matplotlib.pyplot as plt

# Initialize Earth Engine
ee.Initialize()

# Define the list of stations with their coordinates
stations = [
    {"name": "Budhanilkantha", "longitude": 85.378889, "latitude": 27.593056},
    {"name": "Changunarayan", "longitude": 85.325693, "latitude": 27.651677},
    {"name": "Chapagaun", "longitude": 85.4741733, "latitude": 27.7413055},
    {"name": "Naikap", "longitude": 85.32415, "latitude": 27.72863611},
    {"name": "Nagarjun", "longitude": 85.42396944, "latitude": 27.67668056},
    {"name": "Jitpurphedi", "longitude": 85.29671667, "latitude": 27.64377222},
    {"name": "KathmanduAirport", "longitude": 85.42778611, "latitude": 27.77261944}
]


# Base folder where all data will be saved
base_folder = "D:/College/7th Sem/Flood Modelling/Falgun+Chaitra/Bias Correction/Climate Data/2076-2099/SSP585/"

# Date range
start_year = 2076
end_year = 2099

# Define the list of models
model_names = ['MPI-ESM1-2-HR', 'MRI-ESM2-0', 'EC-Earth3', 'MIROC6', 'ACCESS-CM2']
scenario_name = 'ssp585'  # Change scenario name if needed

# Function to process precipitation data for a given year and model
def process_year(year, model_name, point):
    start_date = f'{year}-01-01'
    end_date = f'{year}-12-31'
    
    dataset = ee.ImageCollection("NASA/GDDP-CMIP6") \
        .filterDate(start_date, end_date) \
        .filter(ee.Filter.eq('scenario', scenario_name)) \
        .filter(ee.Filter.eq('model', model_name)) \
        .select('pr')

    # Extract data
    def extract_value(image):
        value = image.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=point,
            scale=27830  # ~28 km spatial resolution
        )
        precipitation_kg_m2_s = value.get('pr')
        precipitation_mm_day = ee.Number(precipitation_kg_m2_s).multiply(86400)  # Convert to mm/day
        return image.set('precipitation', precipitation_mm_day)\
                    .set('date', image.date().format('YYYY-MM-dd'))

    precipitation_data = dataset.map(extract_value)

    # Convert to list
    try:
        precipitation_list = precipitation_data.getInfo()['features']
        year_data = [
            {
                'Date': feature['properties']['date'],
                'Precipitation(mm/day)': feature['properties']['precipitation']  # Use exact heading here
            }
            for feature in precipitation_list
        ]
        return year_data
    except Exception as e:
        print(f"Error processing year {year} for model {model_name}: {e}")
        return []

# Process data for each model
for model_name in model_names:
    print(f"\nProcessing data for model: {model_name}")

    # Define model folder paths
    model_folder = os.path.join(base_folder, model_name)
    model_monthly_folder = os.path.join(model_folder, "Monthly")

    os.makedirs(model_folder, exist_ok=True)
    os.makedirs(model_monthly_folder, exist_ok=True)

    for station in stations:
        station_name = station['name']
        longitude = station['longitude']
        latitude = station['latitude']

        print(f"Processing data for station: {station_name}")

        point = ee.Geometry.Point([longitude, latitude])

        # File paths
        daily_output_path_xlsx = os.path.join(model_folder, f'{station_name}_daily.xlsx')
        monthly_output_path_xlsx = os.path.join(model_monthly_folder, f'{station_name}_monthly.xlsx')
        graph_output_path = os.path.join(model_monthly_folder, f'{station_name}_Avg_Monthly_Precipitation.png')

        # Process each year and combine results
        all_data = []
        for year in range(start_year, end_year + 1):
            print(f"Processing year: {year}")
            yearly_data = process_year(year, model_name, point)
            all_data.extend(yearly_data)

        # Convert to DataFrame and save daily data
        df_daily = pd.DataFrame(all_data)

        # Ensure 'Date' is in datetime format and strip time
        df_daily['Date'] = pd.to_datetime(df_daily['Date'], errors='coerce').dt.date

        # Add missing December 31st for each year
        missing_dates = []
        for year in range(start_year, end_year + 1):
            missing_date = pd.to_datetime(f'{year}-12-31').date()
            if missing_date not in df_daily['Date'].values:
                print(f"Adding missing December 31st for {year} ({station_name}).")
                missing_dates.append({'Date': missing_date, 'Precipitation(mm/day)': 0})
        
        # Append missing dates and sort
        if missing_dates:
            df_daily = pd.concat([df_daily, pd.DataFrame(missing_dates)], ignore_index=True)
        
        df_daily = df_daily.sort_values(by='Date').dropna(subset=['Date'])

        # Save daily data
        df_daily.to_excel(daily_output_path_xlsx, index=False)
        print(f"Daily data for {station_name} saved to {daily_output_path_xlsx}")

        # Convert daily to monthly precipitation
        df_daily['Date'] = pd.to_datetime(df_daily['Date'])
        df_daily['Month'] = df_daily['Date'].dt.month
        df_daily['Year'] = df_daily['Date'].dt.year

        # Sum daily precipitation for each month
        monthly_totals = df_daily.groupby(['Year', 'Month'], as_index=False)['Precipitation(mm/day)'].sum()
        monthly_totals.rename(columns={'Precipitation(mm/day)': 'Total Precipitation (mm/month)'}, inplace=True)

        # Compute average monthly precipitation over all years
        avg_monthly_precipitation = monthly_totals.groupby('Month', as_index=False)['Total Precipitation (mm/month)'].mean()
        avg_monthly_precipitation.rename(columns={'Total Precipitation (mm/month)': 'Average Precipitation (mm/month)'}, inplace=True)

        # Save monthly data
        avg_monthly_precipitation.to_excel(monthly_output_path_xlsx, index=False)
        print(f"Monthly data for {station_name} saved to {monthly_output_path_xlsx}")

        # Plot the average monthly precipitation
        plt.figure(figsize=(10, 6))
        plt.plot(
            avg_monthly_precipitation['Month'],
            avg_monthly_precipitation['Average Precipitation (mm/month)'],
            marker='o',
            linestyle='-',
            color='b',
            label=f'{station_name} Avg. Precipitation (mm/month)'
        )

        # Customize the plot
        plt.title(f'Avg. Monthly Precipitation (2076-2099) - {station_name} ({model_name})', fontsize=16)
        plt.xlabel('Month', fontsize=14)
        plt.ylabel('Avg. Precipitation (mm/month)', fontsize=14)
        plt.xticks(range(1, 13), fontsize=12)
        plt.yticks(fontsize=12)
        plt.grid(axis='both', linestyle='--', alpha=0.7)
        plt.legend(fontsize=12)

        # Save the graph
        plt.savefig(graph_output_path, dpi=300, bbox_inches='tight')
        print(f"Graph for {station_name} saved to {graph_output_path}")