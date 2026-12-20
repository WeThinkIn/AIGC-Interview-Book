# 75. 颜色分类

Hot 100 · 第 98 题 · 技巧

中等 · 算法 · [原题](https://leetcode.cn/problems/sort-colors/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../169/README.md) · [下一题](../31/README.md)

按红、白、蓝的顺序，将表示三种颜色的数组排成三段。

**数据范围与要求**　数组长度为 1 到 300，0、1、2 分别表示红、白、蓝。须原地调整，不能调用库排序。进阶目标是常数空间、一趟扫描。

Python 3 本次推荐[基础解](main.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[基础解](Solution.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/sort-colors/submissions/764031235/) | 90/90 | 0 ms | 100.00% | 18.9 MB | 98.62% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/sort-colors/submissions/764233169/) | 90/90 | 0 ms | 100.00% | 19 MB | 83.86% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/sort-colors/submissions/764170472/) | 90/90 | 0 ms | 100.00% | 11.4 MB | 77.40% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/sort-colors/submissions/764233214/) | 90/90 | 0 ms | 100.00% | 11.4 MB | 77.31% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/sort-colors/submissions/764170524/) | 90/90 | 0 ms | 100.00% | 42.8 MB | 70.52% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/sort-colors/submissions/764233259/) | 90/90 | 0 ms | 100.00% | 42.9 MB | 43.88% |

</div>

## 用三个指针维护已分区与未知区

维护左边界 lo、扫描位置 i 和右边界 hi。遇到 0 把它送往左边界，遇到 1 直接跳过，遇到 2 则与未知区最右端交换并收缩右边界。

### 手推一例

输入为 `nums = [2,0,2,1,1,0]`。

原地修改后的 nums `[0,0,1,1,2,2]`。

遇到第一个 2 时，与末尾的 0 交换，扫描位置先不动。换来的 0 仍要移入左侧区域。若直接跳到下一项，新换入的数就可能留在错误区间。

### 为什么成立

每次循环开始时，lo 左侧全为 0，lo 到 i 之前全为 1，hi 右侧全为 2。每步都能让未知区缩小一个元素，结束时三个区域自然有序。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

从右侧换回的值还没检查，遇到 2 后不能立刻递增 i。输入 [1,2,0] 可以暴露这个错误。

### 如何选解法

只有三种颜色，计数后按段写回可以使用常数个计数器，但要扫描和写回两遍。若追求一趟扫描，就把 0 移向左端、2 移向右端。右边换回来的值还没检查，当前位置必须继续处理。

### Python 3 · 基础解

```python
class Solution:
    def sortColors(self, nums):
        lo = i = 0
        hi = len(nums) - 1
        while i <= hi:
            if nums[i] == 2:
                nums[i], nums[hi] = nums[hi], nums[i]
                hi -= 1
            else:
                if nums[i] == 0:
                    nums[lo], nums[i] = nums[i], nums[lo]
                    lo += 1
                i += 1
```

## Python 3 · 分别统计每种颜色，再按段覆盖

颜色只有三种，第一遍统计每种颜色出现的次数，第二遍按红、白、蓝的顺序覆盖原数组。每个位置只写一次，时间 O(n)，辅助空间 O(1)，代价是要扫描两遍。

### Python 3 · 对照解

```python
class Solution:
    def sortColors(self, nums):
        counts = [0, 0, 0]
        for x in nums:
            counts[x] += 1
        i = 0
        for color, count in enumerate(counts):
            for _ in range(count):
                nums[i] = color
                i += 1
```

## C++ 与 Java 的实现细节

左侧固定零，右侧固定二，中间保留待分类区。与右端交换后当前位置仍未知，不能立即前进。时间 O(n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    void sortColors(vector<int>& nums) {
        int left = 0, i = 0, right = nums.size() - 1;
        while (i <= right) {
            if (nums[i] == 0) {
                nums[i++] = nums[left];
                nums[left++] = 0;
            } else if (nums[i] == 2) {
                nums[i] = nums[right];
                nums[right--] = 2;
            } else
                i++;
        }
    }
};
```

## C++ · 分别统计每种颜色，再按段覆盖

颜色只有三种，第一遍统计每种颜色出现的次数，第二遍按红、白、蓝的顺序覆盖原数组。每个位置只写一次，时间 O(n)，辅助空间 O(1)，代价是要扫描两遍。

### C++ · 对照解

```cpp
class Solution {
public:
    void sortColors(vector<int>& nums) {
        int counts[3] = {};
        for (int x : nums)
            ++counts[x];
        auto it = nums.begin();
        for (int color = 0; color < 3; ++color)
            it = fill_n(it, counts[color], color);
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public void sortColors(int[] nums) {
        int left = 0, i = 0, right = nums.length - 1;
        while (i <= right) {
            if (nums[i] == 0) {
                nums[i++] = nums[left];
                nums[left++] = 0;
            } else if (nums[i] == 2) {
                nums[i] = nums[right];
                nums[right--] = 2;
            } else
                i++;
        }
    }
}
```

## Java · 分别统计每种颜色，再按段覆盖

颜色只有三种，第一遍统计每种颜色出现的次数，第二遍按红、白、蓝的顺序覆盖原数组。每个位置只写一次，时间 O(n)，辅助空间 O(1)，代价是要扫描两遍。

### Java · 对照解

```java
class Solution {
    public void sortColors(int[] nums) {
        int[] counts = new int[3];
        for (int x : nums)
            counts[x]++;
        int i = 0;
        for (int color = 0; color < 3; ++color) {
            Arrays.fill(nums, i, i + counts[color], color);
            i += counts[color];
        }
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 9,840 组输入用于[专项测试](../check_ordered.py)。在 Hot 100 目录运行 `python3 -B check_ordered.py --only 75` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
