# 6. Z 字形变换

中等 · 算法 · [原题](https://leetcode.cn/problems/zigzag-conversion/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../5/README.md) · [下一题](../7/README.md)

把字符依次向下、向上折返排列，再按行读取。

Python 3 推荐先看[基础解](main.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/zigzag-conversion/submissions/764032956/) | 1158/1158 | 11 ms | 55.65% | 19 MB | 82.10% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/zigzag-conversion/submissions/764158359/) | 1158/1158 | 31 ms | 11.06% | 19.1 MB | 75.28% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按折返周期直接取下标

设行数为 r，一次往返占 2(r−1) 个字符。第 i 行先取每个周期中偏移 i 的字符，若为中间行，再取偏移 2(r−1)−i 的字符。

### 为什么成立

同一周期中每个中间行恰有下行和上行两次访问。首尾两行只有一次。按行、按周期依次输出刚好覆盖所有字符。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

只有一行时步长为零，需要直接返回原串。最后一个周期可能缺少上行字符。

### Python 3 · 基础解

```python
class Solution:
    def convert(self, s: str, numRows: int) -> str:
        if numRows < 2 or numRows >= len(s):
            return s
        step = 2 * (numRows - 1)
        answer = []
        for row in range(numRows):
            if row == 0 or row == numRows - 1:
                answer.append(s[row::step])
            else:
                diagonal = step - 2 * row
                for i in range(row, len(s), step):
                    answer.append(s[i])
                    if i + diagonal < len(s):
                        answer.append(s[i + diagonal])
        return "".join(answer)
```

## 交替填入下行和斜行的切片

把首尾两行按周期直接切出，中间行则分别取向下和斜向上两段等差下标，再交错放入一行。

同一周期内向下经过一行的时间一定早于斜向上经过它的时间。末尾不完整的周期至多缺一个斜向字符，所以两列恰好填满偶数位与奇数位。

时间为 O(n)，辅助空间为 O(n)。只有一行或行数不少于字符数时，直接返回原串。

### Python 3 · 对照解

```python
class Solution:
    def convert(self, s, numRows):
        if numRows == 1 or numRows >= len(s):
            return s
        gap = 2 * numRows - 2
        out = [s[::gap]]
        for i in range(1, numRows - 1):
            down = s[i::gap]
            up = s[gap - i :: gap]
            row = [""] * (len(down) + len(up))
            row[::2] = down
            row[1::2] = up
            out.append("".join(row))
        out.append(s[numRows - 1 :: gap])
        return "".join(out)
```

## C++ 与 Java 的实现细节

直接计算每行字符在原串中的周期位置，中间行每周期额外取一个斜线字符。时间 O(n)，不构建二维网格，文本缓冲区 O(n)。

### C++

```cpp
class Solution {
public:
    string convert(string s, int numRows) {
        if (numRows == 1 || numRows >= s.size()) return s;
        int step = 2 * numRows - 2;
        string out;
        out.reserve(s.size());
        for (int r = 0; r < numRows; r++)
            for (int i = r; i < s.size(); i += step) {
                out += s[i];
                int j = i + step - 2 * r;
                if (r && r + 1 < numRows && j < s.size()) out += s[j];
            }
        return out;
    }
};
```

### Java

```java
class Solution {
    public String convert(String s, int numRows) {
        if (numRows == 1 || numRows >= s.length())
            return s;
        int step = numRows * 2 - 2;
        StringBuilder out = new StringBuilder(s.length());
        for (int r = 0; r < numRows; r++)
            for (int i = r; i < s.length(); i += step) {
                out.append(s.charAt(i));
                int j = i + step - 2 * r;
                if (r > 0 && r + 1 < numRows && j < s.length())
                    out.append(s.charAt(j));
            }
        return out.toString();
    }
}
```

## 本地复核

基础解 通过 3 + 100 组、对照解 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
