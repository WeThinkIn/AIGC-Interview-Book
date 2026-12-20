class Solution {
public:
    string complexNumberMultiply(string num1, string num2) {
        int a = stoi(num1), b = stoi(num1.substr(num1.find('+') + 1)), c = stoi(num2),
            d = stoi(num2.substr(num2.find('+') + 1));
        return to_string(a * c - b * d) + "+" + to_string(a * d + b * c) + "i";
    }
};
