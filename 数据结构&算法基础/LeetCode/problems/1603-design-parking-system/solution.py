class ParkingSystem:
    def __init__(self, big, medium, small):
        self.available = [0, big, medium, small]

    def addCar(self, carType):
        if not self.available[carType]:
            return False
        self.available[carType] -= 1
        return True
