# 273. 整数转换英文表示

困难 · 算法 · [原题](https://leetcode.cn/problems/integer-to-english-words/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../272/README.md) · [下一题](../274/README.md)

把非负整数转换为标准英文单词表示。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/integer-to-english-words/submissions/764043454/) | 601/601 | 1 ms | 27.27% | 19 MB | 100.00% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/integer-to-english-words/submissions/764145654/) | 601/601 | 0 ms | 100.00% | 19.3 MB | 59.77% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按千分组分别读出百位和十位

依次取出十亿、百万、千和个位组。每个非零组先读百位，剩余部分若达到二十就拆成整十与个位，否则直接查表。

### 为什么成立

千进制分组唯一决定每个量级的系数。每组至多三位，按位输出非零部分并附上相应量级，拼接就得到完整读法。

时间复杂度为 `O(log(num+1)+1)`，辅助空间为 `O(1)，题设最多四个三位组`。

### 边界条件

整数零单独写作 Zero，其他数跳过全零的组。用空格连接单词，避免多余空格。

### Python 3 · 基础解

```python
class Solution:
    def numberToWords(self, num):
        if num == 0:
            return "Zero"
        small = "Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen Fourteen Fifteen Sixteen Seventeen Eighteen Nineteen".split()
        tens = [
            "",
            "",
        ] + "Twenty Thirty Forty Fifty Sixty Seventy Eighty Ninety".split()
        ans = []
        for div, label in (
            (10**9, "Billion"),
            (10**6, "Million"),
            (1000, "Thousand"),
            (1, ""),
        ):
            group, num = divmod(num, div)
            if group == 0:
                continue
            hundreds, rem = divmod(group, 100)
            if hundreds:
                ans.extend((small[hundreds], "Hundred"))
            if rem >= 20:
                ans.append(tens[rem // 10])
                rem %= 10
            if rem:
                ans.append(small[rem])
            if label:
                ans.append(label)
        return " ".join(ans)
```

## 由最高有效数量级递归拼写

查表处理二十以下的整数和整十数。遇到更大的数，把最高单位的系数与余数分别转成英文，中间补上数量单位。

最高有效单位与系数唯一，余数比该单位小。每次处理的整数都严格减小，且按从大到小的顺序保留非零分组。

时间为 给定 32 位值域下 O(1)，辅助空间为 O(1)。只有输入为零时才输出 Zero。余数为零时不能追加空格或 Zero。

### Python 3 · 对照解

```python
class Solution:
    def numberToWords(self, num):
        small = (
            "Zero",
            "One",
            "Two",
            "Three",
            "Four",
            "Five",
            "Six",
            "Seven",
            "Eight",
            "Nine",
            "Ten",
            "Eleven",
            "Twelve",
            "Thirteen",
            "Fourteen",
            "Fifteen",
            "Sixteen",
            "Seventeen",
            "Eighteen",
            "Nineteen",
        )
        tens = (
            "",
            "",
            "Twenty",
            "Thirty",
            "Forty",
            "Fifty",
            "Sixty",
            "Seventy",
            "Eighty",
            "Ninety",
        )

        def spell(x):
            if x < 20:
                return small[x]
            if x < 100:
                d, r = divmod(x, 10)
                return tens[d] + (" " + small[r] if r else "")
            if x < 1000:
                base, tag = 100, " Hundred"
            elif x < 10**6:
                base, tag = 1000, " Thousand"
            elif x < 10**9:
                base, tag = 10**6, " Million"
            else:
                base, tag = 10**9, " Billion"
            q, r = divmod(x, base)
            return spell(q) + tag + (" " + spell(r) if r else "")

        return spell(num)
```

## C++ 与 Java 的实现细节

从十亿位起，每三位数作为一组。跳过零组，只在已有词与新词之间补空格，数字零单独处理。32 位整数至多四组，时间和辅助空间都有固定上限。

### C++

```cpp
class Solution {
public:
    string numberToWords(int num) {
        if (!num) return "Zero";
        const string small[] = {"",        "One",     "Two",       "Three",    "Four",
                                "Five",    "Six",     "Seven",     "Eight",    "Nine",
                                "Ten",     "Eleven",  "Twelve",    "Thirteen", "Fourteen",
                                "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen"},
                     tens[] = {"",      "",      "Twenty",  "Thirty", "Forty",
                               "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"},
                     scale[] = {"", "Thousand", "Million", "Billion"};
        string out;
        auto add = [&](const string& s) {
            if (s.empty()) return;
            if (!out.empty()) out += ' ';
            out += s;
        };
        for (int u = 3, d = 1000000000; d; d /= 1000, u--) {
            int v = num / d % 1000;
            if (!v) continue;
            if (v >= 100) {
                add(small[v / 100]);
                add("Hundred");
                v %= 100;
            }
            if (v >= 20) {
                add(tens[v / 10]);
                v %= 10;
            }
            add(small[v]);
            add(scale[u]);
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public String numberToWords(int num) {
        if (num == 0) return "Zero";
        String[] small = {"", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight",
                     "Nine", "Ten", "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen",
                     "Sixteen", "Seventeen", "Eighteen", "Nineteen"},
                 tens = {"", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty",
                     "Ninety"},
                 scale = {"", "Thousand", "Million", "Billion"};
        StringJoiner out = new StringJoiner(" ");
        for (int u = 3, d = 1000000000; d > 0; d /= 1000, u--) {
            int v = num / d % 1000;
            if (v == 0) continue;
            if (v >= 100) {
                out.add(small[v / 100]).add("Hundred");
                v %= 100;
            }
            if (v >= 20) {
                out.add(tens[v / 10]);
                v %= 10;
            }
            if (v != 0) out.add(small[v]);
            if (u > 0) out.add(scale[u]);
        }
        return out.toString();
    }
}
```

## 本地复核

基础解 通过 3 + 109 组、对照解 通过 3 + 109 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
