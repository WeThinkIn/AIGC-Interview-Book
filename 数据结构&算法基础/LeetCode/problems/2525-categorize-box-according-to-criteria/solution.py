class Solution:
    def categorizeBox(self, length, width, height, mass):
        large = max(length, width, height) >= 10000 or length * width * height >= 10**9
        heavy = mass >= 100
        return ("Neither", "Bulky", "Heavy", "Both")[int(large) + 2 * heavy]
