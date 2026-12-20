# 31. 下一个排列

Hot 100 · 第 99 题 · 技巧

中等 · 算法 · [原题](https://leetcode.cn/problems/next-permutation/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../75/README.md) · [下一题](../287/README.md)

求字典序中紧跟当前排列的下一个排列。

**数据范围与要求**　数组有 1 到 100 项，元素在 0 到 100 之间，可以重复。必须用常数额外空间原地调整。已是最大排列时回到最小排列。

Python 3 本次推荐[基础解](main.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/next-permutation/submissions/764031278/) | 268/268 | 0 ms | 100.00% | 19 MB | 78.36% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/next-permutation/submissions/764230447/) | 268/268 | 0 ms | 100.00% | 19.3 MB | 10.13% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/next-permutation/submissions/764168105/) | 268/268 | 0 ms | 100.00% | 15.4 MB | 80.94% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/next-permutation/submissions/764230493/) | 268/268 | 1 ms | 2.69% | 15.4 MB | 80.93% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/next-permutation/submissions/764168170/) | 268/268 | 0 ms | 100.00% | 44.2 MB | 31.59% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/next-permutation/submissions/764230543/) | 268/268 | 0 ms | 100.00% | 44.1 MB | 51.53% |

</div>

## 在最靠右的可增位置做最小提升

从右向左找首个 nums[i] 小于 nums[i+1] 的位置。后缀原本非递增，从最右端找到第一个严格大于枢轴的元素并交换，最后反转整个后缀。

### 手推一例

输入为 `nums = [1,3,3,2]`。

原地修改后的 nums `[2,1,3,3]`。

右侧的 [3,3,2] 已经是这三个数的降序排列。把前面的 1 换成后缀中比它大的最小值 2，再将剩余部分排成 [1,3,3]，得到紧邻的下一种排列。

### 为什么成立

非递增后缀已经是其元素能组成的最大排列，所以至少要改变它之前的枢轴。选择最小的可行增量后，后缀仍非递增，将其反转为最小序列就得到了紧邻的后继。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

重复值必须严格比较。整段都非递增时没有枢轴，反转整个数组即可。

### 如何选解法

最长非递增后缀已经是这些元素能形成的最大顺序。把它反转成递增后，可以二分找到严格大于前一个数的最小替换值。后缀反转本身最坏要 O(n)，所以整体仍是线性时间。手动对称交换可以满足常数额外空间要求。

### Python 3 · 基础解

```python
class Solution:
    def nextPermutation(self, nums):
        i = len(nums) - 2
        while i >= 0 and nums[i] >= nums[i + 1]:
            i -= 1
        if i >= 0:
            j = len(nums) - 1
            while nums[j] <= nums[i]:
                j -= 1
            nums[i], nums[j] = nums[j], nums[i]
        lo, hi = i + 1, len(nums) - 1
        while lo < hi:
            nums[lo], nums[hi] = nums[hi], nums[lo]
            lo += 1
            hi -= 1
```

## Python 3 · 先反转后缀，再二分找到替换值

最长非递增后缀反转后变成升序。若后缀已经覆盖全部元素，结果就是最小排列。否则在后缀内查找首个严格大于前一项的值并交换。交换后后缀仍然有序，因此前缀只增大到必要程度，余下部分字典序最小。时间 O(n)，辅助空间 O(1)。

### Python 3 · 对照解

```python
from bisect import bisect_right


class Solution:
    def nextPermutation(self, nums):
        n = len(nums)
        start = n - 1
        while start and nums[start - 1] >= nums[start]:
            start -= 1
        l, r = start, n - 1
        while l < r:
            nums[l], nums[r] = nums[r], nums[l]
            l += 1
            r -= 1
        if start:
            i = start - 1
            j = bisect_right(nums, nums[i], start)
            nums[i], nums[j] = nums[j], nums[i]
```

## C++ 与 Java 的实现细节

C++ 直接使用标准库 next_permutation。Java 手动找最右上升位，交换最小可增量，再把后缀翻成升序。时间 O(n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    void nextPermutation(vector<int>& nums) { next_permutation(nums.begin(), nums.end()); }
};
```

## C++ · 先反转后缀，再二分找到替换值

最长非递增后缀反转后变成升序。若后缀已经覆盖全部元素，结果就是最小排列。否则在后缀内查找首个严格大于前一项的值并交换。交换后后缀仍然有序，因此前缀只增大到必要程度，余下部分字典序最小。时间 O(n)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    void nextPermutation(vector<int>& nums) {
        auto first = nums.end() - 1;
        while (first != nums.begin() && *(first - 1) >= *first)
            --first;
        reverse(first, nums.end());
        if (first != nums.begin()) {
            auto pivot = first - 1;
            auto p = upper_bound(first, nums.end(), *pivot);
            iter_swap(pivot, p);
        }
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public void nextPermutation(int[] nums) {
        int k = nums.length - 2;
        while (k >= 0 && nums[k] >= nums[k + 1]) k--;
        if (k >= 0) {
            int j = nums.length - 1;
            while (nums[j] <= nums[k]) j--;
            int t = nums[k];
            nums[k] = nums[j];
            nums[j] = t;
        }
        for (int l = k + 1, r = nums.length - 1; l < r; l++, r--) {
            int t = nums[l];
            nums[l] = nums[r];
            nums[r] = t;
        }
    }
}
```

## Java · 先反转后缀，再二分找到替换值

最长非递增后缀反转后变成升序。若后缀已经覆盖全部元素，结果就是最小排列。否则在后缀内查找首个严格大于前一项的值并交换。交换后后缀仍然有序，因此前缀只增大到必要程度，余下部分字典序最小。时间 O(n)，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public void nextPermutation(int[] nums) {
        int n = nums.length, start = n - 1;
        while (start > 0 && nums[start - 1] >= nums[start])
            start--;
        for (int l = start, r = n - 1; l < r; l++, r--) {
            int t = nums[l];
            nums[l] = nums[r];
            nums[r] = t;
        }
        if (start == 0) return;
        int x = nums[start - 1], lo = start, hi = n - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (nums[mid] <= x)
                lo = mid + 1;
            else
                hi = mid;
        }
        nums[start - 1] = nums[lo];
        nums[lo] = x;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 9,840 组输入用于[专项测试](../check_ordered.py)。在 Hot 100 目录运行 `python3 -B check_ordered.py --only 31` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
