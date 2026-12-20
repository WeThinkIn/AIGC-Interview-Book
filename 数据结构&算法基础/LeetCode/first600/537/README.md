# 537. 复数乘法

中等 · 算法 · [原题](https://leetcode.cn/problems/complex-number-multiplication/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../536/README.md) · [下一题](../538/README.md)

计算两个给定复数的积并按规定格式输出。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/complex-number-multiplication/submissions/764054153/) | 56/56 | 1 ms | 0.00% | 18.9 MB | 100.00% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/complex-number-multiplication/submissions/764147544/) | 56/56 | 0 ms | 100.00% | 19.3 MB | 9.84% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 拆分实部与虚部后展开乘法

去掉结尾的 i，按固定分隔符加号拆成两个整数，展开乘法后分别合并实部和虚部。

### 为什么成立

两个虚部相乘时 i 的平方等于负一，所以实部为 ac−bd；两个交叉项都带 i，所以虚部为 ad+bc。

时间复杂度为 `O(1)，按题目固定数值范围`，辅助空间为 `O(1)`。

### 边界条件

虚部为负时依旧保留加号，负号属于虚部整数本身。

### Python 3 · 基础解

```python
class Solution:
    def complexNumberMultiply(self, num1, num2):
        a, b = map(int, num1[:-1].split("+"))
        c, d = map(int, num2[:-1].split("+"))
        return f"{a * c - b * d}+{a * d + b * c}i"
```

## 按加号分隔实部和虚部

只按第一个加号分隔，去掉虚部末尾的 i，负号交给整数解析处理。展开乘积后一次拼出字符串。

两个虚部的乘积为 −bd，实部因此为 ac−bd。其余交叉项的系数为 ad+bc，恰好是虚部。

时间为 O(1)，系数范围固定，辅助空间为 O(1)。输入 1+-1i 中加号仍是分隔符。结果的虚部即使为负，也要保留分隔用的加号。

### Python 3 · 对照解

```python
class Solution:
    def complexNumberMultiply(self, num1, num2):
        a, _, b = num1.partition("+")
        c, _, d = num2.partition("+")
        a, b, c, d = int(a), int(b[:-1]), int(c), int(d[:-1])
        return f"{a * c - b * d}+{a * d + b * c}i"
```

## C++ 与 Java 的实现细节

题面始终以加号分隔实部和虚部，因此保留加号后可能出现的负号。按复数乘法直接合并实部与虚部，输出保留加号。时间 O(输入长度)，解析空间受题面数值范围限制。

### C++

```cpp
class Solution {
public:
    string complexNumberMultiply(string num1, string num2) {
        int a = stoi(num1), b = stoi(num1.substr(num1.find('+') + 1)), c = stoi(num2),
            d = stoi(num2.substr(num2.find('+') + 1));
        return to_string(a * c - b * d) + "+" + to_string(a * d + b * c) + "i";
    }
};
```

### Java

```java
class Solution {
    public String complexNumberMultiply(String num1, String num2) {
        int i = num1.indexOf('+'), j = num2.indexOf('+');
        int a = Integer.parseInt(num1.substring(0, i)),
            b = Integer.parseInt(num1.substring(i + 1, num1.length() - 1)),
            c = Integer.parseInt(num2.substring(0, j)),
            d = Integer.parseInt(num2.substring(j + 1, num2.length() - 1));
        return (a * c - b * d) + "+" + (a * d + b * c) + "i";
    }
}
```

## 本地复核

基础解 通过 2 + 50 组、对照解 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
