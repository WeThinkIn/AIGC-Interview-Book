# 220. 存在重复元素 III

困难 · 算法 · [原题](https://leetcode.cn/problems/contains-duplicate-iii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../219/README.md) · [下一题](../221/README.md)

找两个不同位置的元素，要求下标差不超过 k 且数值差不超过 t。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/contains-duplicate-iii/submissions/764039882/) | 58/58 | 162 ms | 55.05% | 36.2 MB | 62.39% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/contains-duplicate-iii/submissions/764145240/) | 58/58 | 78 ms | 100.00% | 39.9 MB | 5.03% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 以允许差值加一为桶宽，维护最近 k 个数

把每个数字按宽度 t+1 做整除分桶，先检查当前桶，再检查相邻两桶。检查完成后放入当前值并移除过期数字。

### 为什么成立

同一桶内任意两数的差都不超过 t。相隔两桶以上的值至少相差 t+2，只有相邻桶需要逐值判断。在还没有找到答案时，每桶至多保存一个数。

时间复杂度为 `期望 O(n)`，辅助空间为 `O(min(n,k))`。

### 边界条件

负数分桶需要向下取整，Python 的整除正好满足要求。先检查再删除能保留下标差恰好为 k 的合法配对。

### Python 3 · 基础解

```python
class Solution:
    def containsNearbyAlmostDuplicate(self, nums, k, t):
        if k == 0:
            return False
        width = t + 1
        buckets = {}
        for i, x in enumerate(nums):
            key = x // width
            if (
                key in buckets
                or abs(x - buckets.get(key - 1, x + width)) <= t
                or abs(x - buckets.get(key + 1, x + width)) <= t
            ):
                return True
            buckets[key] = x
            if i >= k:
                del buckets[nums[i - k] // width]
        return False
```

## 按差值是否为零分别使用最近位置和相邻桶

差值为零时只查同值的最近位置。其他情况下，用差值上界加一作桶宽，在滑动窗口内查同桶和两个邻桶。

同桶整数之差严格小于桶宽，隔开一个桶的数之差一定超限。只有左右邻桶还需要单独比较。若先前没有返回，同桶最多保留一个元素。

时间为 期望 O(n)，辅助空间为 零差值 O(n)，其余 O(indexDiff)。负数要使用向下取整除法。先检查再删除最旧元素，才能覆盖下标距离恰等于上界的数对。

### Python 3 · 对照解

```python
class Solution:
    def containsNearbyAlmostDuplicate(self, nums, indexDiff, valueDiff):
        if not indexDiff:
            return False
        if valueDiff == 0:
            last = {}
            for i, x in enumerate(nums):
                if i - last.get(x, -indexDiff - 1) <= indexDiff:
                    return True
                last[x] = i
            return False
        width = valueDiff + 1
        bucket = {}
        for i, x in enumerate(nums):
            b = x // width
            if b in bucket:
                return True
            if b - 1 in bucket and x - bucket[b - 1] < width:
                return True
            if b + 1 in bucket and bucket[b + 1] - x < width:
                return True
            bucket[b] = x
            if i >= indexDiff:
                del bucket[nums[i - indexDiff] // width]
        return False
```

## C++ 与 Java 的实现细节

以值差上限加一作为桶宽。落在同一桶内必然合格，相邻桶需要再核实实际差值。将坐标平移到非负区间并用 64 位计算，避免负数整除问题。期望时间 O(n)，空间 O(min(n,k+1))。

### C++

```cpp
class Solution {
public:
    bool containsNearbyAlmostDuplicate(vector<int>& nums, int indexDiff, int valueDiff) {
        long long w = (long long)valueDiff + 1, base = INT_MIN;
        unordered_map<long long, long long> buckets;
        for (int i = 0; i < nums.size(); i++) {
            if (i > indexDiff) buckets.erase((nums[i - indexDiff - 1] - base) / w);
            long long x = nums[i], b = (x - base) / w;
            for (long long v = b - 1; v <= b + 1; v++) {
                auto p = buckets.find(v);
                if (p != buckets.end() && abs(p->second - x) < w) return true;
            }
            buckets[b] = x;
        }
        return false;
    }
};
```

### Java

```java
class Solution {
    public boolean containsNearbyAlmostDuplicate(int[] nums, int indexDiff, int valueDiff) {
        long w = (long) valueDiff + 1, base = Integer.MIN_VALUE;
        Map<Long, Long> buckets = new HashMap<>();
        for (int i = 0; i < nums.length; i++) {
            if (i > indexDiff) buckets.remove((nums[i - indexDiff - 1] - base) / w);
            long x = nums[i], b = (x - base) / w;
            for (long v = b - 1; v <= b + 1; v++) {
                Long y = buckets.get(v);
                if (y != null && Math.abs(y - x) < w) return true;
            }
            buckets.put(b, x);
        }
        return false;
    }
}
```

## 本地复核

基础解 通过 2 + 90 组、对照解 通过 2 + 90 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
