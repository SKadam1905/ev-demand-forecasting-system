# EV Charging Stations Dataset

## Overview
This dataset contains information about **Electric Vehicle (EV) charging stations** across multiple cities in the United States.  
It is designed for **data analysis, geospatial mapping, machine learning, and application development**.

The dataset is **cleaned and formatted**, providing key attributes such as station name, location, ratings, connectors, and operational details.

---

## Dataset Details

- **Number of records:** 2,567  
- **Format:** CSV (`ev_data.csv`)  

### Columns

| Column Name       | Description |
|------------------|-------------|
| `name`            | Name of the charging station |
| `latitude`        | Latitude coordinate |
| `longitude`       | Longitude coordinate |
| `rating`          | Average user rating (1–5) |
| `review_count`    | Number of reviews |
| `address`         | Full address of the station |
| `city`            | City where the station is located |
| `state`           | State where the station is located |
| `zip`             | ZIP code |
| `phone`           | Contact phone number (if available) |
| `hours`           | Weekly opening hours |
| `num_connectors`  | Number of charging connectors available |
| `total_kw`        | Total charging capacity in kW |
| `website`         | Official website link of the station (if available) |

---

## Sample Data

| name                   | latitude | longitude | rating | review_count | address                         | city     | state     | zip   | phone       | hours                                      | num_connectors | total_kw | website                     |
|------------------------|----------|-----------|--------|--------------|---------------------------------|----------|-----------|-------|------------|-------------------------------------------|----------------|----------|-----------------------------|
| Revel Charging Station | 40.7102  | -73.9849  | 3.2    | 45           | 299 South St Pier 36, New York | New York | New York  | 10002 |            | Mon-Sun: Open 24 hours                     | 2              | 640      | https://gorevel.com/charge |
| Tesla Supercharger     | 40.7171  | -73.9919  | 2.3    | 3            | 59 Allen St, New York, NY 10002 | New York | New York  | 10002 |            | Mon-Sun: 5 AM–12 AM                        | 1              | 72       | https://www.tesla.com       |

---

## Potential Use Cases

1. **Mapping & Visualization**  
   - Plot stations on a map using `folium` or `plotly`.  
   - Identify areas with high/low EV infrastructure.

2. **Urban Planning / Policy Making**  
   - Assist city planners in deploying new charging stations.  
   - Analyze the density and coverage of EV infrastructure.

3. **EV App Development**  
   - Build apps to help EV users locate nearby stations.  
   - Recommend stations based on connector type or power capacity.

4. **Data Science & ML Projects**  
   - Predict station ratings based on features.  
   - Cluster stations by city or region for density analysis.  
   - Analyze user preferences and station popularity.

5. **Business Insights**  
   - Identify underserved cities or high-demand areas.  
   - Study competitor networks and charging capacities.

---

## Data Source
The dataset was compiled using the **EV Charge Finder API** and further cleaned and structured for analysis.

---

## License
This dataset can be shared, used, and built upon under **CC BY 4.0**, while giving credit to the original creator.
