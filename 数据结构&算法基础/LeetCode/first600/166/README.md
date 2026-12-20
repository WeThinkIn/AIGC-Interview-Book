# 166. 分数到小数

中等 · 算法 · [原题](https://leetcode.cn/problems/fraction-to-recurring-decimal/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../165/README.md) · [下一题](../167/README.md)

将有理数写成十进制字符串，循环小数用括号标出循环部分。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/fraction-to-recurring-decimal/submissions/764038781/) | 42/42 | 1 ms | 22.22% | 19.2 MB | 71.93% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/fraction-to-recurring-decimal/submissions/764041810/) | 42/42 | 0 ms | 100.00% | 19.2 MB | 77.19% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用余数定位循环节

先单独处理符号与整数部分，再模拟竖式除法。每次生成下一位前记录余数及其对应的输出下标。

### 为什么成立

固定分母后，余数唯一决定下一位和后续余数。同一余数再次出现时，两次下标之间的所有数字会反复生成。

时间复杂度为 `O(L)，L 为结果长度`，辅助空间为 `O(L)`。

### 边界条件

余数为零应立即结束。先用绝对值做除法，符号按乘积决定，避免输出负零。

### Python 3 · 基础解

```python
class Solution:
    def fractionToDecimal(self, numerator, denominator):
        sign = "-" if numerator * denominator < 0 else ""
        d = abs(denominator)
        whole, rest = divmod(abs(numerator), d)
        head = sign + str(whole)
        if not rest:
            return head
        seen, digits = {}, []
        while rest and rest not in seen:
            seen[rest] = len(digits)
            digit, rest = divmod(rest * 10, d)
            digits.append(str(digit))
        if rest:
            digits.insert(seen[rest], "(")
            digits.append(")")
        return head + "." + "".join(digits)
```

## 把余数定位到输出片段

先存符号、整数和小数点，随后记录每个非零余数对应的下一个输出片段下标，商直接查数字字符表。

固定分母后，余数决定下一位和下一个余数。首次重复时两次位置间的数位会无限重复，余数先归零时表示有限小数。

时间为 O(L)，L 为表示长度，辅助空间为 O(L)。零要避免输出负号。下标按片段计，不依赖整数部分有多少位。

### Python 3 · 对照解

```python
class Solution:
    def fractionToDecimal(self, numerator, denominator):
        if numerator == 0:
            return "0"
        sign = "-" if (numerator < 0) != (denominator < 0) else ""
        base = abs(denominator)
        integer, r = divmod(abs(numerator), base)
        out = [sign, str(integer)]
        if r:
            out.append(".")
        positions = {}
        while r:
            if r in positions:
                out.insert(positions[r], "(")
                out.append(")")
                break
            positions[r] = len(out)
            q, r = divmod(10 * r, base)
            out.append("0123456789"[q])
        return "".join(out)
```

## C++ 与 Java 的实现细节

用 64 位绝对值处理最小负数。每步长除法之前登记余数对应的输出位置，同一余数再次出现时后续数字必然循环。若输出长度为 L，期望时间和空间均为 O(L)。

### C++

```cpp
class Solution {
public:
    string fractionToDecimal(int numerator, int denominator) {
        if (!numerator) return "0";
        long long a = abs((long long)numerator), b = abs((long long)denominator);
        string ans = (numerator < 0) != (denominator < 0) ? "-" : "";
        ans += to_string(a / b);
        a %= b;
        if (!a) return ans;
        ans += '.';
        unordered_map<long long, int> pos;
        while (a && !pos.count(a)) {
            pos[a] = ans.size();
            a *= 10;
            ans += char('0' + a / b);
            a %= b;
        }
        if (a) {
            ans.insert(pos[a], "(");
            ans += ')';
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public String fractionToDecimal(int numerator, int denominator) {
        if (numerator == 0)
            return "0";
        long a = Math.abs((long) numerator), b = Math.abs((long) denominator);
        StringBuilder out = new StringBuilder();
        if ((numerator < 0) != (denominator < 0))
            out.append('-');
        out.append(a / b);
        a %= b;
        if (a == 0)
            return out.toString();
        out.append('.');
        Map<Long, Integer> pos = new HashMap<>();
        while (a != 0 && !pos.containsKey(a)) {
            pos.put(a, out.length());
            a *= 10;
            out.append(a / b);
            a %= b;
        }
        if (a != 0) {
            out.insert(pos.get(a).intValue(), '(');
            out.append(')');
        }
        return out.toString();
    }
}
```

## 本地复核

基础解 通过 3 + 125 组、对照解 通过 3 + 125 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
