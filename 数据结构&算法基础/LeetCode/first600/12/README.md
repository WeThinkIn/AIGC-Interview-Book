# 12. 整数转罗马数字

中等 · 算法 · [原题](https://leetcode.cn/problems/integer-to-roman/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../11/README.md) · [下一题](../13/README.md)

把 1 至 3999 的整数转换成规范罗马数字。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/integer-to-roman/submissions/764033244/) | 3999/3999 | 2 ms | 82.26% | 19 MB | 78.55% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 分别编码十进制的四个数位

把千、百、十、个四个数位拆开。各位分别查表，按从高到低的顺序拼接。表中已写入 4 和 9 对应的减法组合。

### 为什么成立

罗马数字的规范写法按数位依次编码。每个数位唯一决定这一段符号，四段拼接即可。题目只涉及固定的四位数。

时间复杂度为 `O(1)`，辅助空间为 `O(1)`。

### 边界条件

例如 49 应拆成 40 和 9，得到 XLIX，不能把 1 从 50 中一次减去。

### Python 3

```python
class Solution:
    def intToRoman(self, num: int) -> str:
        return (
            ("", "M", "MM", "MMM")[num // 1000]
            + ("", "C", "CC", "CCC", "CD", "D", "DC", "DCC", "DCCC", "CM")[
                num // 100 % 10
            ]
            + ("", "X", "XX", "XXX", "XL", "L", "LX", "LXX", "LXXX", "XC")[
                num // 10 % 10
            ]
            + ("", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX")[num % 10]
        )
```

## C++ 与 Java 的实现细节

把六种减法写法当作完整面额，与普通面额一起从大到小取用。题设数值在 1 到 3999 之间，表长和输出长度都有常数上界。

### C++

```cpp
class Solution {
public:
    string intToRoman(int num) {
        static const int values[] = {1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1};
        static const char* symbols[] = {"M",  "CM", "D",  "CD", "C",  "XC", "L",
                                        "XL", "X",  "IX", "V",  "IV", "I"};
        string s;
        for (int i = 0; num; i++)
            while (num >= values[i]) {
                num -= values[i];
                s += symbols[i];
            }
        return s;
    }
};
```

### Java

```java
class Solution {
    private static final int[] VALUES = {1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1};
    private static final String[] SIGNS = {
        "M", "CM", "D", "CD", "C", "XC", "L", "XL", "X", "IX", "V", "IV", "I"};
    public String intToRoman(int num) {
        StringBuilder out = new StringBuilder();
        for (int i = 0; num > 0; i++)
            while (num >= VALUES[i]) {
                num -= VALUES[i];
                out.append(SIGNS[i]);
            }
        return out.toString();
    }
}
```

## 本地复核

Python 3 通过 3 + 3999 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
