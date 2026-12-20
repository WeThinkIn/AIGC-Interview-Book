# 2468. 根据限制分割消息

[力扣中国站原题](https://leetcode.cn/problems/split-message-based-on-limit/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

将消息分成尽量少的片段，每段附带当前编号和总段数，除末段外都必须正好达到长度上限。

## 按分段总数递增累计编号开销

依次试探总段数，维护从一到当前编号的数位总和，扣掉所有编号、总数和三个固定符号后算出可放正文的总容量。第一次容量足够时按各自剩余长度截取正文。

## 为什么成立

总段数跨过十进制位数边界时，先前所有后缀都会变长，所以总容量可能下降。顺序试探能找到真正的最小值。上一种段数仍放不下全文，故新方案的前几段填满后必然还有正文留给最后一段。

## Python 3 实现

```python
class Solution:
    def splitMessage(self, message, limit):
        n = len(message)
        digits = 0
        for parts in range(1, n + 1):
            width = len(str(parts))
            if limit <= 3 + 2 * width:
                return []
            digits += width
            if parts * (limit - 3 - width) - digits >= n:
                ans = []
                i = 0
                for j in range(1, parts + 1):
                    suffix = f"<{j}/{parts}>"
                    end = i + limit - len(suffix)
                    ans.append(message[i:end] + suffix)
                    i = end
                return ans
        return []
```

时间为 O(n log(n+1))，含编号转换与输出，辅助空间为 O(log(n+1))，不计返回值。

## 边界与验证

如果最后一段的后缀已挤掉全部正文空间，继续扩大编号也无法改善。无合法分割时返回空数组。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
