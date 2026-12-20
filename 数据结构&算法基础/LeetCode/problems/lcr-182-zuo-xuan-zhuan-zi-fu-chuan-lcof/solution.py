class Solution:
    def dynamicPassword(self, password, target):
        return password[target:] + password[:target]
