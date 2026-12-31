import csv
import math
import os
import random
import numpy as np
import matplotlib.pyplot as plt

DATA_FILE="daily_data.csv"
RESULTS_FILE="results.txt"

def make_data(filename):
    """Make one year of synthetic data,only if the file is missing."""
    if os.path.exists(filename):
        return
    random.seed(71)
    with open(filename,"w",newline="")as file:
        writer=csv.writer(file)
        writer.writerow(("day","temperature_C","demand_MW"))
        for day in range(1,366):
            temp=22+5*math.sin(2*math.pi*(day-20)/365)+random.gauss(0,2)
            demand=500+12*temp+random.gauss(0,25)
            writer.writerow((day,round(temp,2),round(demand,2)))
    
def check_row(row):
    """Return (temperature, demand), or raise ValueError for a bad row."""
    if len(row)!=3:
        raise ValueError("wrong number of values")
    day,temp,demand=row
    temp=float(temp)
    demand=float(demand)
    if not 0<=temp<=50:
        raise ValueError("temperature out of range")
    if not 0<demand<=5000:
        raise ValueError("demand out of range")
    return temp,demand

def read_data(filename):
    """Read good rows into two lists and report the bad ones."""
    temps=list()
    demands=list()
    with open(filename,newline="")as file:
        reader=csv.reader(file)
        next(reader,None)
        for row in reader:
            try:
                temp,demand=check_row(row)
            except ValueError as error:
                print("Skipped line",reader.line_num,":",error)
                continue
            temps.append(temp)
            demands.append(demand)
        return np.array(temps),np.array(demands)
    
def fit_line(x,y):
    """Return the least-squares slope and intercept."""
    x=np.array(x)
    y=np.array(y)
    if len(x)!=len(y) or len(x)<2:
        raise ValueError("need two or more pairs")
    if x.min()==x.max():
        raise ValueError("temperatures are all the same")
    slope=np.sum((x-x.mean())*(y-y.mean()))/np.sum((x-x.mean())**2)
    intercept=y.mean()-slope*x.mean()
    return slope,intercept

def r_squared(actual,predicted):
    """Return R squared,the share of variation explained."""
    actual=np.array(actual)
    errors=np.sum((actual-np.array(predicted))**2)
    total=np.sum((actual-actual.mean())**2)
    return 1-errors/total

def is_rejected(function,value1=None):
    """Return True if the function refuses the input."""
    try:
        if value1 is None:
            function((2,2,2),(1,2,3))
        else:    
            function(value1)    
    except ValueError:        
         return True        
    return False

def run_tests():
    """Run normal,boundary and invalid tests."""
    slope,intercept=fit_line((1,2,3),(2,4,6))
    tests=(
        ("Hand: slope 2,intercept 0",np.isclose(slope,2)and np.isclose(intercept,0)),
        ("Hand: R squared 0.875",np.isclose(r_squared((2,4,6),(2,4,5)),0.875)),
        ("Normal row accepted",check_row(("1","25","800"))==(25,800)),
        ("Boundary: 50 C accepted",check_row(("1","50","800"))==(50,800)),
        ("Invalid: 51 C rejected",is_rejected(check_row,("1","51","800"))),
        ("Invalid: missing value rejected",is_rejected(check_row,("1","","800"))),
        ("Invalid: text rejected",is_rejected(check_row,("1","hot","800"))),
        ("Invalid: same temperatures rejected",is_rejected(fit_line)),
     )
    for name,passed in tests:
        if passed:
            print("PASS",name)
        else:
            print("FAIL",name)
def save_results(filename,temps,demands,slope,intercept,line_r2,quad_r2):
    """Write the answers and predictionsto a results file."""
    with open(filename,"w") as file:
        print("Rows used:",len(temps),file=file)
        print("Slope(MW per C):",round(slope,4),file=file)
        print("Intercept (MW):",round(intercept,4),file=file)
        print("R squared (line):",round(line_r2,4),file=file)
        print("R squared (quadratic):",round(quad_r2,4),file=file)
        for t in (18,24,30,45):
            note=""
            if t<temps.min() or t>temps.max():
                note="(outside data range,do not trust)"
            print(t,"C:",round(slope*t+intercept,1),"MW",note,file=file)
            
def plot_data(temps,demands,slope,intercept,quad):
    """Plot the data,the fitted line and the quadratic."""
    x=np.linspace(temps.min(),temps.max(),200)
    plt.scatter(temps,demands,s=12,label="Data")
    plt.plot(x,slope*x+intercept,color="red",label="Fitted line")
    plt.plot(x,np.polyval(quad,x),color="black",linestyle="--",label="Quadratic")
    plt.xlabel("Temperature (C)")
    plt.ylabel("Demand (MW)")
    plt.title("Electricity demand vs temperature")
    plt.legend()
    plt.savefig("demand_fit.png")
    plt.show()
    
def main():
    """tie all functions together."""
    run_tests()
    make_data(DATA_FILE)
    temps,demands=read_data(DATA_FILE)
    try:
        slope,intercept=fit_line(temps,demands)
    except ValueError as error:
        print("Cannot fit a line:",error)
        return
    print("numpy.polyfit:",np.polyfit(temps,demands,1))
    quad=np.polyfit(temps,demands,2)
    line_r2=r_squared(demands,slope*temps+intercept)
    quad_r2=r_squared(demands,np.polyval(quad,temps))
    save_results(RESULTS_FILE,temps,demands,slope,intercept,line_r2,quad_r2)
    with open(RESULTS_FILE) as file:
        print(file.read())
    plot_data(temps,demands,slope,intercept,quad)
    
main()
        
    
        
        
        
         
    
    

        

        