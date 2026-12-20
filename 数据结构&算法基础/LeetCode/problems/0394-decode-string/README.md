# 394. 字符串解码

[中国站原题](https://leetcode.cn/problems/decode-string/) · 栈 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/decode-string/submissions/764029927/)已核对 36/36 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 32.89%。 [查看同语言对比](../../官方判题.md)

展开形如 k[片段] 的重复编码，片段内可以继续嵌套，倍数可能有多位。

## 把每层的重复次数与外部片段一起压栈

数字按十进制累积。遇到左括号时保存当前倍数和外部片段列表，在新层重新开始。遇到右括号时把本层片段拼起来并重复指定次数，作为一个完整片段放回外层。

## 为什么成立

栈按尚未闭合的括号层次保存上下文，每次出栈只还原最近未闭合的那一层。B 为各次拼接和展开写入的字符总量，L 为最终输出长度。嵌套时同一批字符可能被多次复制。

## Python 3

```python
class Solution:
    def decodeString(self, s):
        stack = []
        count, parts = 0, []
        for ch in s:
            if ch.isdigit():
                count = count * 10 + int(ch)
            elif ch == "[":
                stack.append((count, parts))
                count, parts = 0, []
            elif ch == "]":
                repeat, before = stack.pop()
                before.append("".join(parts) * repeat)
                parts = before
            else:
                parts.append(ch)
        return "".join(parts)
```

时间为 O(n + B)，辅助空间为 O(n + L)。

## 边界与验证

例如 2[a3[b]] 的内部先展开为 bbb，再拼成 abbb 重复两次。倍数必须支持多位，不能逐个数字单独入栈。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 最小栈](../0155-min-stack/README.md) · [下一题 · 每日温度](../0739-daily-temperatures/README.md)
