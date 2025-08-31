# Jupyter Notebooks

This directory contains Jupyter notebooks for the pedestrian detection project.

## Data Exploration Notebook

The `data_exploration.ipynb` notebook provides comprehensive analysis of the pedestrian detection dataset including:

1. **System Requirements Check** - Verifies system capabilities
2. **Dataset Loading** - Loads and explores the INRIA Person Dataset
3. **Class Distribution Analysis** - Analyzes balance between pedestrian and non-pedestrian classes
4. **Image Characteristics** - Examines image dimensions, aspect ratios, and file sizes
5. **Sample Visualization** - Displays sample images from each class
6. **Data Preprocessing Analysis** - Shows the effects of preprocessing steps
7. **Data Quality Assessment** - Identifies potential data quality issues
8. **Summary and Insights** - Provides recommendations for model development

## Usage

1. Start Jupyter Notebook:
   ```bash
   jupyter notebook
   ```

2. Navigate to this directory and open `data_exploration.ipynb`

3. Run cells sequentially to explore the data

## Requirements

Make sure you have installed all project dependencies:
```bash
pip install -r ../requirements.txt
```

## Output

The notebook generates various visualizations and saves them to the `../reports/` directory:
- Class distribution plots
- Image characteristic histograms
- Sample image visualizations
- Data quality analysis charts
