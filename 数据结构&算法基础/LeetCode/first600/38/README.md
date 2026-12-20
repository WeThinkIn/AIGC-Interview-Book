# 38. 外观数列

中等 · 算法 · [原题](https://leetcode.cn/problems/count-and-say/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../37/README.md) · [下一题](../39/README.md)

从字符串 1 出发，重复用连续数字的个数和数字本身描述前一项，求第 n 项。

两份 Python 3 实现的已知成绩持平或缺少比较项，保留两版，默认先读基础解。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/count-and-say/submissions/764033889/) | 30/30 | 11 ms | 32.43% | 19.5 MB | 5.07% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/count-and-say/submissions/764041062/) | 30/30 | 11 ms | 32.43% | 19.5 MB | 5.07% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 依次编码连续相同的数字

用 groupby 划分相邻且相等的字符。按出现顺序向片段列表追加这一段的长度和数字，然后一次性连接。

### 为什么成立

每个位置只属于一个极大的连续段。按顺序连接所有段的描述正是下一项定义，重复 n−1 次得到目标。

时间复杂度为 `O(各轮字符串长度之和)`，辅助空间为 `O(最长一轮的字符串长度)`。

### 边界条件

相同字符若被其他字符隔开，要分别计数。例如 1211 的开头与结尾两段 1 不能合并。

### Python 3 · 基础解

```python
from itertools import groupby


class Solution:
    def countAndSay(self, n: int) -> str:
        text = "1"
        for _ in range(n - 1):
            parts = []
            for digit, run in groupby(text):
                parts.append(str(len(list(run))))
                parts.append(digit)
            text = "".join(parts)
        return text
```

## 按连续段批量编码

正则的内层分组记录该段首字符，回引只接收和它相同的后续字符。外层分组保存整个连续段。

贪婪重复在第一个不同的字符处停止。各段按原顺序覆盖整项，每段只输出一次长度与字符，因此每轮都恰好生成下一项。

时间为 O(各项长度之和)，辅助空间为 O(最长项长度)。n 等于一时直接返回初值。批量匹配会暂存所有连续段。

### Python 3 · 对照解

```python
import re


class Solution:
    def countAndSay(self, n):
        term = "1"
        runs = re.compile(r"((.)\2*)")
        for _ in range(1, n):
            term = "".join(str(len(run)) + digit for run, digit in runs.findall(term))
        return term
```

## C++ 与 Java 的实现细节

每轮读取一段相邻的相同字符，按长度、字符的次序追加到新串。总时间与各轮字符数之和成正比，只需同时保留相邻两轮。

### C++

```cpp
class Solution {
public:
    string countAndSay(int n) {
        string s = "1";
        while (--n) {
            string next;
            for (int i = 0, j; i < s.size(); i = j) {
                j = i + 1;
                while (j < s.size() && s[j] == s[i]) j++;
                next += to_string(j - i);
                next += s[i];
            }
            s.swap(next);
        }
        return s;
    }
};
```

### Java

```java
class Solution {
    public String countAndSay(int n) {
        String s = "1";
        while (--n > 0) {
            StringBuilder next = new StringBuilder();
            for (int i = 0, j; i < s.length(); i = j) {
                j = i + 1;
                while (j < s.length() && s.charAt(j) == s.charAt(i)) j++;
                next.append(j - i).append(s.charAt(i));
            }
            s = next.toString();
        }
        return s;
    }
}
```

## 本地复核

基础解 通过 2 + 30 组、对照解 通过 2 + 30 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
