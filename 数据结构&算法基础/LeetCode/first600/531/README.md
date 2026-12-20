# 531. 孤独像素 I

中等 · 算法 · [原题](https://leetcode.cn/problems/lonely-pixel-i/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../530/README.md) · [下一题](../532/README.md)

统计所在行、列都只有自身一个黑点的像素。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0531.Lonely%20Pixel%20I/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按列保留唯一黑点的行状态

每行先判断黑点是否唯一，再给含黑点的列加一，并记录当前行是否只有一个黑点。最后检查列计数和对应标记。

### 为什么成立

一列恰有一个黑点时，保存的行标记只会写入一次，恰好来自这个黑点。多黑点列在最终筛选时统一排除。

时间复杂度为 `O(mn)`，辅助空间为 `O(n)`。

### 边界条件

空白列不能入选。遇到多个黑点的行仍需更新列计数。

### Python 3

```python
class Solution:
    def findLonelyPixel(self, picture):
        cols = [0] * len(picture[0])
        solo = [False] * len(cols)
        for row in picture:
            single = row.count("B") == 1
            for j, c in enumerate(row):
                if c == "B":
                    cols[j] += 1
                    solo[j] = single
        return sum(c == 1 and flag for c, flag in zip(cols, solo))
```

## C++ 与 Java 的实现细节

扫描每行时统计黑点，并记下恰有一个黑点的行对应哪一列。最终只保留该列也恰好有一个黑点的位置。时间 O(mn)，额外空间 O(n)。

### C++

```cpp
class Solution {
public:
    int findLonelyPixel(vector<vector<char>>& picture) {
        int m = picture.size(), n = picture[0].size(), ans = 0;
        vector<int> count(n), only(n, -1);
        for (int i = 0; i < m; i++) {
            int row = 0, k = -1;
            for (int j = 0; j < n; j++)
                if (picture[i][j] == 'B') {
                    row++;
                    count[j]++;
                    k = j;
                }
            if (row == 1) only[k] = i;
        }
        for (int j = 0; j < n; j++)
            if (count[j] == 1 && only[j] >= 0) ans++;
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int findLonelyPixel(char[][] picture) {
        int m = picture.length, n = picture[0].length, ans = 0;
        int[] count = new int[n], only = new int[n];
        Arrays.fill(only, -1);
        for (int i = 0; i < m; i++) {
            int row = 0, k = -1;
            for (int j = 0; j < n; j++)
                if (picture[i][j] == 'B') {
                    row++;
                    count[j]++;
                    k = j;
                }
            if (row == 1) only[k] = i;
        }
        for (int j = 0; j < n; j++)
            if (count[j] == 1 && only[j] >= 0) ans++;
        return ans;
    }
}
```

## 本地复核

Python 3 通过 100 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
