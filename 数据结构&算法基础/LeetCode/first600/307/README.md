# 307. 区域和检索 - 数组可修改

中等 · 算法 · [原题](https://leetcode.cn/problems/range-sum-query-mutable/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../306/README.md) · [下一题](../308/README.md)

数组允许单点赋值，并要快速查询任意闭区间的元素和。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/range-sum-query-mutable/submissions/764044054/) | 16/16 | 294 ms | 90.67% | 37.5 MB | 73.60% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 线性构造树状数组

树状数组的一基位置 i 存储以 i 结尾、长度为最低置位值的区间和。建表时从小到大把已完成的区间传给父节点。修改时沿父节点累加新旧差值。

### 为什么成立

查询前缀时每次消去最低置位，就能按互不重叠的区间覆盖整个前缀。单点修改沿相反方向只经过包含该点的区间，因此所有区间和始终正确。

时间复杂度为 `初始化 O(n)，修改和查询 O(log n)`，辅助空间为 `O(n)`。

### 边界条件

外部下标从零开始，内部从一开始。赋值操作要换算成差值，不能把新值直接加到树上。

### Python 3

```python
class NumArray:
    def __init__(self, nums):
        self.a = nums[:]
        self.bit = [0] + nums[:]
        for i in range(1, len(self.bit)):
            j = i + (i & -i)
            if j < len(self.bit):
                self.bit[j] += self.bit[i]

    def update(self, index, val):
        diff = val - self.a[index]
        self.a[index] = val
        i = index + 1
        while i < len(self.bit):
            self.bit[i] += diff
            i += i & -i

    def _sum(self, i):
        total = 0
        while i:
            total += self.bit[i]
            i -= i & -i
        return total

    def sumRange(self, left, right):
        return self._sum(right + 1) - self._sum(left)
```

## C++ 与 Java 的实现细节

树状数组按最低置位划分前缀。建树时把每段累计值传给直接上级，线性完成初始化。更新时传播新旧值之差，区间查询做两次前缀和。建树和空间 O(n)，操作 O(log n)。

### C++

```cpp
class NumArray {
    vector<int> values, bit;
    int prefix(int i) {
        int s = 0;
        for (; i; i -= i & -i)
            s += bit[i];
        return s;
    }

public:
    NumArray(vector<int>& nums) : values(nums), bit(nums.size() + 1) {
        for (int i = 1; i < bit.size(); i++) {
            bit[i] += nums[i - 1];
            int p = i + (i & -i);
            if (p < bit.size()) bit[p] += bit[i];
        }
    }
    void update(int index, int val) {
        int delta = val - values[index];
        values[index] = val;
        for (int i = index + 1; i < bit.size(); i += i & -i)
            bit[i] += delta;
    }
    int sumRange(int left, int right) {
        return prefix(right + 1) - prefix(left);
    }
};
```

### Java

```java
class NumArray {
    private final int[] values, bit;
    private int prefix(int i) {
        int s = 0;
        for (; i > 0; i -= i & -i)
            s += bit[i];
        return s;
    }
    public NumArray(int[] nums) {
        values = nums.clone();
        bit = new int[nums.length + 1];
        for (int i = 1; i < bit.length; i++) {
            bit[i] += nums[i - 1];
            int p = i + (i & -i);
            if (p < bit.length) bit[p] += bit[i];
        }
    }
    public void update(int index, int val) {
        int delta = val - values[index];
        values[index] = val;
        for (int i = index + 1; i < bit.length; i += i & -i)
            bit[i] += delta;
    }
    public int sumRange(int left, int right) {
        return prefix(right + 1) - prefix(left);
    }
}
```

## 本地复核

Python 3 通过 1 + 75 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
