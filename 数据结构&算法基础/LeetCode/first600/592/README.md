# 592. 分数加减运算

中等 · 算法 · [原题](https://leetcode.cn/problems/fraction-addition-and-subtraction/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../591/README.md) · [下一题](../593/README.md)

计算分数加减式并输出最简分数。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/fraction-addition-and-subtraction/submissions/764148888/) | 105/105 | 1 ms | 20.00% | 19.3 MB | 43.33% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/fraction-addition-and-subtraction/submissions/764161978/) | 105/105 | 0 ms | 100.00% | 19.1 MB | 85.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 通分后逐项约分

取出每一项带符号的分子与正分母，和累计结果交叉相乘后相加，再除以最大公因数。

### 为什么成立

若当前结果为 a/b，加入 c/d 等于 (ad+bc)/(bd)。同时除以最大公因数保持分值不变且恢复最简形式，所以每轮都代表原表达式已处理的前缀。

时间复杂度为 `O(L + k log D)，k 为项数，D 为中间数值规模`，辅助空间为 `O(L)，L 为表达式长度`。

### 边界条件

负号随分子一起解析。结果为零时最大公因数等于分母，最终自然得到 0/1。

### Python 3 · 基础解

```python
import re
from math import gcd


class Solution:
    def fractionAddition(self, expression):
        a, b = 0, 1
        for top, bottom in re.findall(r"([+-]?[0-9]+)/([0-9]+)", expression):
            c, d = int(top), int(bottom)
            a, b = a * d + c * b, b * d
            g = gcd(a, b)
            a //= g
            b //= g
        return f"{a}/{b}"
```

## 使用分母一到十的最小公倍数统一通分

先把减号转换为加上负数，把表达式分成若干带符号的分数。全部分母都整除 2520，将各项的分子放大到统一分母后相加，最后只约分一次。

2520 是一到十的最小公倍数。通分没有改变任一分数的值，整数求和精确无误，最后除以总分子与分母的最大公约数得到最简结果。

时间为 O(n)，辅助空间为 O(n)，用于拆分算式。开头为负号时跳过拆出的空项。总和为零时约分得到零分之一。

### Python 3 · 对照解

```python
from math import gcd


class Solution:
    def fractionAddition(self, expression):
        total = 0
        for term in expression.replace("-", "+-").split("+"):
            if term:
                a, b = term.split("/")
                total += int(a) * (2520 // int(b))
        d = gcd(total, 2520)
        return f"{total // d}/{2520 // d}"
```

## C++ 与 Java 的实现细节

逐项读取带符号的分子和正分母，交叉相乘做加法，每一步立刻用最大公约数约分。零分子最终也会约成 0/1。题面分母最大为 10，按固定整数范围计时间 O(n)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    string fractionAddition(string expression) {
        int a = 0, b = 1, i = 0, n = expression.size();
        while (i < n) {
            int sign = 1;
            if (expression[i] == '-' || expression[i] == '+')
                sign = expression[i++] == '-' ? -1 : 1;
            int x = 0, y = 0;
            while (expression[i] != '/')
                x = x * 10 + expression[i++] - '0';
            i++;
            while (i < n && isdigit(expression[i]))
                y = y * 10 + expression[i++] - '0';
            a = a * y + sign * x * b;
            b *= y;
            int g = gcd(abs(a), b);
            a /= g;
            b /= g;
        }
        return to_string(a) + "/" + to_string(b);
    }
};
```

### Java

```java
class Solution {
    public String fractionAddition(String expression) {
        int a = 0, b = 1, i = 0, n = expression.length();
        while (i < n) {
            int sign = 1;
            if (expression.charAt(i) == '-' || expression.charAt(i) == '+')
                sign = expression.charAt(i++) == '-' ? -1 : 1;
            int x = 0, y = 0;
            while (expression.charAt(i) != '/')
                x = x * 10 + expression.charAt(i++) - '0';
            i++;
            while (i < n && Character.isDigit(expression.charAt(i)))
                y = y * 10 + expression.charAt(i++) - '0';
            a = a * y + sign * x * b;
            b *= y;
            int g = Math.abs(a), d = b;
            while (d != 0) {
                int t = g % d;
                g = d;
                d = t;
            }
            a /= g;
            b /= g;
        }
        return a + "/" + b;
    }
}
```

## 本地复核

基础解 通过 3 + 50 组、对照解 通过 3 + 50 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
