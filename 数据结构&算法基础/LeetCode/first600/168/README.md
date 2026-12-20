# 168. Excel 表列名称

简单 · 算法 · [原题](https://leetcode.cn/problems/excel-sheet-column-title/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../167/README.md) · [下一题](../169/README.md)

将正整数列号转换为由大写字母构成的表格列名。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/excel-sheet-column-title/submissions/764038912/) | 22/22 | 0 ms | 100.00% | 19.1 MB | 39.82% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 每轮先减一再取余

每轮先减一，将一到二十六平移到零到二十五，再用余数确定最低位字母，商作为剩余前缀继续转换。

### 为什么成立

列号恰可写成 26 乘以前缀值再加末位字母的一基编号。减一后的商与余数就唯一给出了这两部分。

时间复杂度为 `O(log₂₆ n)`，辅助空间为 `O(log₂₆ n)`。

### 边界条件

26 应当输出 Z。最后要反转由低位到高位收集的字符。

### Python 3

```python
class Solution:
    def convertToTitle(self, columnNumber):
        out = []
        while columnNumber:
            columnNumber, d = divmod(columnNumber - 1, 26)
            out.append(chr(65 + d))
        return "".join(reversed(out))
```

## C++ 与 Java 的实现细节

字母表对应一到二十六，取余前先减一，把余数映射到零到二十五。低位先产生，最后翻转。时间和输出长度均为 O(log₂₆ n)。

### C++

```cpp
class Solution {
public:
    string convertToTitle(int columnNumber) {
        string out;
        while (columnNumber) {
            --columnNumber;
            out += char('A' + columnNumber % 26);
            columnNumber /= 26;
        }
        reverse(out.begin(), out.end());
        return out;
    }
};
```

### Java

```java
class Solution {
    public String convertToTitle(int columnNumber) {
        StringBuilder out = new StringBuilder();
        while (columnNumber > 0) {
            --columnNumber;
            out.append((char) ('A' + columnNumber % 26));
            columnNumber /= 26;
        }
        return out.reverse().toString();
    }
}
```

## 本地复核

Python 3 通过 3 + 107 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
