# 2424. 最长上传前缀

[力扣中国站原题](https://leetcode.cn/problems/longest-uploaded-prefix/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

视频可以乱序上传，查询从一开始连续上传完毕的最长前缀长度。

## 记录尚未上传的最小编号

用字节数组标记上传状态，指针始终从上一次缺失的位置继续。查询时只要当前编号已上传就向后移动，返回指针减一。

## 为什么成立

上传后不会撤销，所以已确认的完整前缀永不缩短。查询停在最早未上传的编号，前面恰好都是已完成视频。同一编号最多被指针跨过一次。

## Python 3 实现

```python
class LUPrefix:
    def __init__(self, n):
        self.data = bytearray(n + 2)
        self.next = 1

    def upload(self, video):
        self.data[video] = 1

    def longest(self):
        while self.data[self.next]:
            self.next += 1
        return self.next - 1
```

时间为 初始化 O(n)，上传 O(1)，所有查询总计 O(n + q)，辅助空间为 O(n)。

## 边界与验证

预留末尾哨兵处理全部上传的情况。编号一尚未上传时最长前缀长度为零。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

并查集 · 设计 · 树状数组 · 线段树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
