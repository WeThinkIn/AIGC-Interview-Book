# 91. 解码方法

[力扣中国站原题](https://leetcode.cn/problems/decode-ways/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0001-0100.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比相同，内存击败百分比更高。[本题判题记录](https://leetcode.cn/problems/decode-ways/submissions/764041346/)已核对 269/269 个用例。运行时间 1 ms，击败 **44.32%**，内存 19 MB，击败 89.72%。 [查看同语言对比](../../官方判题.md)

将数字串切成 1 至 26 对应的编码，求合法切分方式总数。

## 按末尾消耗一位或两位分类

用两个变量保存前一位和前两位结束时的切分数。末位非零即可单独解码，末两位组成 10 至 26 时还可以合并解码。

## 为什么成立

每个合法切分的最后一段长度只能为 1 或 2。分别移去它后得到的前缀恰好对应两个旧状态，两类方案互不重叠。

## Python 3 实现

```python
class Solution:
    def numDecodings(self, s: str) -> int:
        two, one = 1, int(s[0] != "0")
        for i in range(1, len(s)):
            current = one if s[i] != "0" else 0
            if s[i - 1] == "1" or (s[i - 1] == "2" and s[i] <= "6"):
                current += two
            two, one = one, current
        return one
```

时间为 O(n)，辅助空间为 O(1) 个整数。

## 对照实现 · 流式计数并提前终止

从左到右保留上一个字符和两个相邻前缀的计数，分别尝试用一位和两位结束当前前缀。若计数归零立即退出。

第一次归零时，前一前缀仍有合法拆法，因此当前字符只能是零，并且不能与前一个字符配对。零也不能开启下一组，后续再长都无法恢复。

时间为 O(n)，辅助空间为 O(1)。用空前缀的一种拆法初始化。10 和 20 只允许整体解码。

```python
class Solution:
    def numDecodings(self, s):
        previous = ""
        older, ways = 0, 1
        for c in s:
            single = ways if c != "0" else 0
            if previous == "1" or (previous == "2" and c <= "6"):
                single += older
            if not single:
                return 0
            older, ways, previous = ways, single, c
        return ways
```

## 边界与验证

0 无法单独解码，但 10 和 20 合法。06 有前导零，不能作为 6 处理。

本地通过 3 组公开输入和 110 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
