# 35. 搜索插入位置

简单 · 算法 · [原题](https://leetcode.cn/problems/search-insert-position/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../34/README.md) · [下一题](../36/README.md)

在升序数组中找到目标下标。若目标不存在，返回保持顺序时应该插入的位置。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/search-insert-position/submissions/764029584/) | 68/68 | 0 ms | 100.00% | 19.8 MB | 45.08% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/search-insert-position/submissions/764168583/) | 68/68 | 0 ms | 100.00% | 13.2 MB | 96.80% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/search-insert-position/submissions/764168644/) | 68/68 | 0 ms | 100.00% | 44.3 MB | 5.82% |

</div>

## 找第一个不小于目标的位置

借助 bisect_left 在半开区间二分。小于目标的元素落在答案左侧，不小于目标的元素落在答案及其右侧。

### 为什么成立

返回位置之前的值都比目标小，之后都大于或等于目标。若目标存在，该位置恰好是第一次出现的位置，若不存在，它就是唯一的有序插入边界。

时间复杂度为 `O(log n)`，辅助空间为 `O(1)`。

### 边界条件

目标大于最大值时答案是数组长度。只需返回位置，无需真的插入并移动后缀。

### Python 3

```python
from bisect import bisect_left


class Solution:
    def searchInsert(self, nums, target):
        return bisect_left(nums, target)
```

## C++ 与 Java 的实现细节

把搜索目标统一为第一个大于等于给定值的位置。半开区间允许答案恰好等于数组长度。时间 O(log n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int searchInsert(vector<int>& nums, int target) {
        return lower_bound(nums.begin(), nums.end(), target) - nums.begin();
    }
};
```

### Java

```java
class Solution {
    public int searchInsert(int[] nums, int target) {
        int l = 0, r = nums.length;
        while (l < r) {
            int m = (l + r) >>> 1;
            if (nums[m] < target)
                l = m + 1;
            else
                r = m;
        }
        return l;
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
