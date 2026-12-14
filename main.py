try:
    marks=int(input("Enter your marks: "))
    if 90<=marks<=100:
        print("Excellent!")
    elif marks>100:
        print("Marks cannot exceed 100.")
    elif marks<0:
        print("Marks cannot be negative.")
    elif 75<=marks<90:
        print("Good job!")
    elif 50<=marks<74:
        print("Keep practicing!")
    else:
        print("Needs improvement!")
except ValueError:
    print("Invalid input. Please enter a numeric value.")