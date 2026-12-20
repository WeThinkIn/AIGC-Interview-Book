# 6. Z 字形变换

[力扣中国站原题](https://leetcode.cn/problems/zigzag-conversion/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0001-0100.md)

本次实测优先选用[主实现](solution.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/zigzag-conversion/submissions/764032956/)已核对 1158/1158 个用例。运行时间 11 ms，击败 **55.65%**，内存 19 MB，击败 82.10%。 [查看同语言对比](../../官方判题.md)

把字符依次向下、向上折返排列，再按行读取。

## 按折返周期直接取下标

设行数为 r，一次往返占 2(r−1) 个字符。第 i 行先取每个周期中偏移 i 的字符，若为中间行，再取偏移 2(r−1)−i 的字符。

## 为什么成立

同一周期中每个中间行恰有下行和上行两次访问。首尾两行只有一次。按行、按周期依次输出刚好覆盖所有字符。

## Python 3 实现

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

时间为 O(n)，辅助空间为 O(n)。

## 对照实现 · 交替填入下行和斜行的切片

把首尾两行按周期直接切出，中间行则分别取向下和斜向上两段等差下标，再交错放入一行。

同一周期内向下经过一行的时间一定早于斜向上经过它的时间。末尾不完整的周期至多缺一个斜向字符，所以两列恰好填满偶数位与奇数位。

时间为 O(n)，辅助空间为 O(n)。只有一行或行数不少于字符数时，直接返回原串。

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

## 边界与验证

只有一行时步长为零，需要直接返回原串。最后一个周期可能缺少上行字符。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
