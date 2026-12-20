# 8. 字符串转换整数 (atoi)

中等 · 算法 · [原题](https://leetcode.cn/problems/string-to-integer-atoi/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../7/README.md) · [下一题](../9/README.md)

忽略开头的空格，读取一个可选符号和连续数字，将结果截到有符号 32 位整数范围。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/string-to-integer-atoi/submissions/764033065/) | 1096/1096 | 2 ms | 47.38% | 19 MB | 89.58% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/string-to-integer-atoi/submissions/764040998/) | 1096/1096 | 1 ms | 56.11% | 18.9 MB | 99.81% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 只消费合法数字前缀

游标只向前移动。每次追加十进制数字前，比较当前数与边界去掉末位后的值。已确定越界时可以直接返回边界。

### 为什么成立

追加数字只会增大绝对值或保持为零，因此越界不能靠后续数字消除。数字循环在首个非数字字符前结束，后面的文本无法改变结果。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

只处理第一个符号。输入 +-12 得到 0，输入 42.7 得到 42，负数一侧的绝对值上限比正数多 1。

### Python 3 · 基础解

```python
class Solution:
    def myAtoi(self, s: str) -> int:
        n, i = len(s), 0
        while i < n and s[i] == " ":
            i += 1
        negative = i < n and s[i] == "-"
        if i < n and s[i] in "+-":
            i += 1
        result = 0
        last = 8 if negative else 7
        while i < n and "0" <= s[i] <= "9":
            digit = ord(s[i]) - 48
            if result > 214748364 or (result == 214748364 and digit > last):
                return -2147483648 if negative else 2147483647
            result = result * 10 + digit
            i += 1
        return -result if negative else result
```

## 截取至多十一位有效数字

去掉开头的空格、至多一个符号和连续前导零。手动遍历接下来的至多十一位数字，按十进制逐位累加，一遇到非数字就停止。

任意十一位且首位非零的数都超过正负两个界限。更长的前缀截成十一位后，饱和结果不变。零或缺少有效数字都返回零。

时间为 O(n)，辅助空间为 O(n)，字符串切片及去除前缀会生成副本。先去掉前导零再限长。负数的绝对值上限比正数多一。

### Python 3 · 对照解

```python
class Solution:
    def myAtoi(self, s):
        s = s.lstrip(" ")
        negative = s.startswith("-")
        if s.startswith(("-", "+")):
            s = s[1:]
        s = s.lstrip("0")
        value = 0
        for ch in s[:11]:
            if not "0" <= ch <= "9":
                break
            value = value * 10 + ord(ch) - 48
        if negative:
            return -min(value, 2147483648)
        return min(value, 2147483647)
```

## C++ 与 Java 的实现细节

先处理空格和可选符号，再按负数累计，使最小负数也能精确表示。乘十和扣除下一位前都检查边界。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int myAtoi(string s) {
        int n = s.size(), i = 0;
        while (i < n && s[i] == ' ') i++;
        bool neg = i < n && s[i] == '-';
        if (i < n && (s[i] == '-' || s[i] == '+')) i++;
        int v = 0, limit = neg ? INT_MIN : -INT_MAX;
        while (i < n && s[i] >= '0' && s[i] <= '9') {
            int digit = s[i] - '0';
            if (v < limit / 10 || v * 10 < limit + digit) return neg ? INT_MIN : INT_MAX;
            v = v * 10 - digit;
            i++;
        }
        return neg ? v : -v;
    }
};
```

### Java

```java
class Solution {
    public int myAtoi(String s) {
        int n = s.length(), i = 0;
        while (i < n && s.charAt(i) == ' ') i++;
        boolean neg = i < n && s.charAt(i) == '-';
        if (i < n && (s.charAt(i) == '-' || s.charAt(i) == '+'))
            i++;
        int v = 0, limit = neg ? Integer.MIN_VALUE : -Integer.MAX_VALUE;
        while (i < n && s.charAt(i) >= '0' && s.charAt(i) <= '9') {
            int digit = s.charAt(i) - '0';
            if (v < limit / 10 || v * 10 < limit + digit)
                return neg ? Integer.MIN_VALUE : Integer.MAX_VALUE;
            v = v * 10 - digit;
            i++;
        }
        return neg ? v : -v;
    }
}
```

## 本地复核

基础解 通过 5 + 112 组、对照解 通过 5 + 112 组、C++ 通过 5 + 12 组、Java 通过 5 + 12 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
