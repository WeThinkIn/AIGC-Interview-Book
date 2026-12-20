# 224. 基本计算器

困难 · 算法 · [原题](https://leetcode.cn/problems/basic-calculator/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../223/README.md) · [下一题](../225/README.md)

计算只含整数、加减、空格和括号的有效算式，支持一元负号。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/basic-calculator/submissions/764042801/) | 49/49 | 34 ms | 96.53% | 19.8 MB | 96.08% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 栈中保存括号外的累计符号

把括号外的符号乘进内部每一项。进入括号就把当前符号压栈，遇到加减时先结算上一个数，再由栈顶决定下一项的实际符号。

### 为什么成立

只含加减的算式展开后，每个数的系数等于各层符号的乘积。栈顶记录当前层的外部乘积，扫描该层加减号即可确定每个系数。

时间复杂度为 `O(n)`，辅助空间为 `O(d)，d 为括号嵌套深度`。

### 边界条件

遇右括号要结清末项并清空数字。首位的负号和括号前的负号都可由初始值零统一处理。

### Python 3

```python
class Solution:
    def calculate(self, s):
        total = value = 0
        sign = 1
        outer = [1]
        for ch in s:
            if ch.isdigit():
                value = value * 10 + ord(ch) - 48
            elif ch in "+-":
                total += sign * value
                value = 0
                sign = outer[-1] if ch == "+" else -outer[-1]
            elif ch == "(":
                outer.append(sign)
            elif ch == ")":
                total += sign * value
                value = 0
                outer.pop()
        return total + sign * value
```

## C++ 与 Java 的实现细节

每层括号只需记住整层相对于最外层的正负号。读到加减号时乘上当前环境的符号，数字读完后立即累加。时间 O(n)，栈空间 O(嵌套深度)。

### C++

```cpp
class Solution {
public:
    int calculate(string s) {
        vector<int> signs{1};
        int sign = 1;
        long long ans = 0;
        for (int i = 0; i < s.size();) {
            char c = s[i++];
            if (c == ' ') continue;
            if (c == '+' || c == '-')
                sign = signs.back() * (c == '+' ? 1 : -1);
            else if (c == '(')
                signs.push_back(sign);
            else if (c == ')')
                signs.pop_back();
            else {
                long long num = c - '0';
                while (i < s.size() && s[i] >= '0' && s[i] <= '9')
                    num = num * 10 + s[i++] - '0';
                ans += sign * num;
            }
        }
        return (int)ans;
    }
};
```

### Java

```java
class Solution {
    public int calculate(String s) {
        Deque<Integer> signs = new ArrayDeque<>();
        signs.push(1);
        int sign = 1;
        long ans = 0;
        for (int i = 0; i < s.length();) {
            char c = s.charAt(i++);
            if (c == ' ') continue;
            if (c == '+' || c == '-')
                sign = signs.peek() * (c == '+' ? 1 : -1);
            else if (c == '(')
                signs.push(sign);
            else if (c == ')')
                signs.pop();
            else {
                long num = c - '0';
                while (i < s.length() && s.charAt(i) >= '0' && s.charAt(i) <= '9')
                    num = num * 10 + s.charAt(i++) - '0';
                ans += sign * num;
            }
        }
        return (int) ans;
    }
}
```

## 本地复核

Python 3 通过 3 + 104 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
