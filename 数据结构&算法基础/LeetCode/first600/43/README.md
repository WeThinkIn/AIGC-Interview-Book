# 43. 字符串相乘

中等 · 算法 · [原题](https://leetcode.cn/problems/multiply-strings/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../42/README.md) · [下一题](../44/README.md)

输入为两个非负整数的十进制字符串，不能把整串直接转成整数相乘。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/multiply-strings/submissions/764033996/) | 311/311 | 2 ms | 99.87% | 19.2 MB | 33.75% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 以四个十进制数字为一组做竖式乘法

逐字符拆成小端的一万进制块。将第 i 块与第 j 块的乘积加到 i+j 位置，用整除与余数把进位传给下一个块。

### 为什么成立

块下标就是一万的幂次，两个幂相乘时指数相加。每一步将总值分解成低块和进位，数值保持不变。处理完所有交叉乘积就得到完整结果。

时间复杂度为 `O(mn)`，辅助空间为 `O(m+n)`。

### 边界条件

最高块正常输出，其余块必须补足四位。每次相乘后马上进位，避免用一个大整数保存完整输入。

### Python 3

```python
class Solution:
    def multiply(self, num1: str, num2: str) -> str:
        if num1 == "0" or num2 == "0":
            return "0"

        def digits(text):
            blocks, value, factor = [], 0, 1
            for ch in reversed(text):
                value += (ord(ch) - 48) * factor
                factor *= 10
                if factor == 10000:
                    blocks.append(value)
                    value, factor = 0, 1
            if factor != 1:
                blocks.append(value)
            return blocks

        a, b = digits(num1), digits(num2)
        result = [0] * (len(a) + len(b))
        for i, x in enumerate(a):
            carry = 0
            for j, y in enumerate(b):
                carry, result[i + j] = divmod(result[i + j] + x * y + carry, 10000)
            result[i + len(b)] = carry
        if not result[-1]:
            result.pop()
        return str(result[-1]) + "".join(f"{x:04d}" for x in reversed(result[:-1]))
```

## C++ 与 Java 的实现细节

从最低位向上做竖式乘法，下标 i 和 j 的乘积直接累加到 i+j+1，进位放在左邻位置。时间 O(mn)，空间 O(m+n)，无需大整数库。

### C++

```cpp
class Solution {
public:
    string multiply(string num1, string num2) {
        if (num1 == "0" || num2 == "0") return "0";
        int m = num1.size(), n = num2.size();
        vector<int> digits(m + n);
        for (int i = m - 1; i >= 0; i--)
            for (int j = n - 1; j >= 0; j--) {
                int p = i + j + 1;
                int v = (num1[i] - '0') * (num2[j] - '0') + digits[p];
                digits[p] = v % 10;
                digits[p - 1] += v / 10;
            }
        string out;
        for (int i = !digits[0]; i < m + n; i++) out += char('0' + digits[i]);
        return out;
    }
};
```

### Java

```java
class Solution {
    public String multiply(String num1, String num2) {
        if (num1.equals("0") || num2.equals("0"))
            return "0";
        int m = num1.length(), n = num2.length();
        int[] digits = new int[m + n];
        for (int i = m - 1; i >= 0; i--)
            for (int j = n - 1; j >= 0; j--) {
                int p = i + j + 1;
                int v = (num1.charAt(i) - '0') * (num2.charAt(j) - '0') + digits[p];
                digits[p] = v % 10;
                digits[p - 1] += v / 10;
            }
        StringBuilder out = new StringBuilder(m + n);
        for (int i = digits[0] == 0 ? 1 : 0; i < m + n; i++) out.append(digits[i]);
        return out.toString();
    }
}
```

## 本地复核

Python 3 通过 2 + 125 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
