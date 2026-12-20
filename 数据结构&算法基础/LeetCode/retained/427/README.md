# 427. 建立四叉树

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/427/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 把每行转成字节串后批量检测纯色区块

区块颜色取左上角格子，用每行的 count 检查这段是否全等。遇到第一行异色即可分割，整片相同则只创建一个叶子。相比先建满树再合并，纯色区域省去大量节点。最坏时间 O(n² log n)，行编码占用 O(n²) 空间，递归深度 O(log n)。

该 Python 3 版本已通过 2 组公开样例和 46 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def construct(self, grid):
        rows = list(map(bytes, grid))

        def build(r, c, w):
            v = rows[r][c]
            if w > 1:
                for i in range(r, r + w):
                    if rows[i].count(v, c, c + w) != w:
                        k = w // 2
                        a = build(r, c, k)
                        b = build(r, c + k, k)
                        d = build(r + k, c, k)
                        e = build(r + k, c + k, k)
                        return Node(True, False, a, b, d, e)
            return Node(bool(v), True, None, None, None, None)

        return build(0, 0, len(rows))
```
