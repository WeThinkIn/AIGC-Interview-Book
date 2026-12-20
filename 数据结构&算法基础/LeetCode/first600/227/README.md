# 227. 基本计算器 II

中等 · 算法 · [原题](https://leetcode.cn/problems/basic-calculator-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../226/README.md) · [下一题](../228/README.md)

计算由非负整数和加减乘除组成的有效算式，除法向零截断。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/basic-calculator-ii/submissions/764042905/) | 111/111 | 49 ms | 85.57% | 20.6 MB | 92.72% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 保留最后一项处理乘除优先级

保存已经结束的加法项总和与还可能继续乘除的带符号项。读完数字后，按它前面的运算符更新这两部分。

### 为什么成立

乘除只影响当前项，遇加减才表示此前一项完整。把每个乘除链按从左到右的次序计算并加总，等价于按运算优先级求值。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

负数直接整除会向下取整，需要先按绝对值整除再恢复符号。末尾带空格时也要结算最后的数字。

### Python 3

```python
class Solution:
    def calculate(self, s):
        total = term = num = 0
        op = "+"
        for i, ch in enumerate(s):
            if ch.isdigit():
                num = num * 10 + ord(ch) - 48
            if ch in "+-*/" or i == len(s) - 1:
                if op == "+":
                    total += term
                    term = num
                elif op == "-":
                    total += term
                    term = -num
                elif op == "*":
                    term *= num
                else:
                    term = term // num if term >= 0 else -((-term) // num)
                op = ch
                num = 0
        return total + term
```

## C++ 与 Java 的实现细节

把尚未结束的乘除链单独存为带符号的一项，遇到下一项加减才并入总和。两种语言的整数除法都会向零截断。一次扫描耗时 O(n)，额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    int calculate(string s) {
        long long total = 0, term = 0, value = 0;
        char op = '+';
        for (int i = 0; i <= s.size(); i++) {
            char c = i == s.size() ? '+' : s[i];
            if (c == ' ') continue;
            if (c >= '0' && c <= '9') {
                value = value * 10 + c - '0';
                continue;
            }
            if (op == '+' || op == '-') {
                total += term;
                term = op == '+' ? value : -value;
            } else if (op == '*')
                term *= value;
            else
                term /= value;
            value = 0;
            op = c;
        }
        return (int)(total + term);
    }
};
```

### Java

```java
class Solution {
    public int calculate(String s) {
        long total = 0, term = 0, value = 0;
        char op = '+';
        for (int i = 0; i <= s.length(); i++) {
            char c = i == s.length() ? '+' : s.charAt(i);
            if (c == ' ') continue;
            if (c >= '0' && c <= '9') {
                value = value * 10 + c - '0';
                continue;
            }
            if (op == '+' || op == '-') {
                total += term;
                term = op == '+' ? value : -value;
            } else if (op == '*')
                term *= value;
            else
                term /= value;
            value = 0;
            op = c;
        }
        return (int) (total + term);
    }
}
```

## 本地复核

Python 3 通过 3 + 104 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
