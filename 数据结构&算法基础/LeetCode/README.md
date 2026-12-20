# 力扣中国站题解

[**Hot 100 三语言题解**](hot100/README.md) · [同题多解实测](hot100/实测对照.md) · [八个优化实例](hot100/优化实例.md) · [Python 3 本机对照](hot100/本机性能对照.md) · [C++ 与 Java 本机对照](hot100/C++与Java本机对照.md) · [本地复现](hot100/复现.md) · [题单外保留的解法](retained/README.md)

[中国站 Hot 100](https://leetcode.cn/studyplan/top-100-liked/) 共 17 个主题，100 道题。每题均提供 Python 3、C++ 和 Java 源码，100 道题已在三种语言中全部通过。逐题页面列出时间与内存击败百分比、官方用例数和提交详情。

## 历史题库

[第 1–600 题原有快照](first600/README.md)完整保留了算法、数据库和 Shell 题解。与 Hot 100 重合的题目，请从上方三语言题单查看更新后的实现与成绩。[Hot 100 旧版 Python 3 导航](Hot100.md)也可继续使用。

## 原有 Python 3 算法题库


[按题号与系列检索](题库索引.md) · [第 1 到 100 题](catalog/0001-0100.md) · [Hot 100](Hot100.md) · [官方成绩与对照实验](官方判题.md)

题库收录 4004 道算法题的目录。3460 道免费题中，2339 道已有本书的 Python 3 实现与本地测试，577 道已核对官方通过记录。题库索引将第三方参考来源单列，前 600 题中的会员题本地实现在上方独立目录中。

## Hot 100 学习路线

[按题单查找](Hot100.md) · [回到数据结构与算法基础](../readme.md) · [官方判题与推荐源码](官方判题.md) · [两种实现的本机对比](本地对比.md)

依照[中国站题单](https://leetcode.cn/studyplan/top-100-liked/)的顺序收录 17 个主题、100 道题。每题均给出思路、正确性说明、复杂度与可运行源码。100 道题已完成本地测试，已核对官方通过记录 100 道。表中时间击败百分比对应各题实测选用的实现，横线表示还没有可核对的官方成绩。

建议先用「两数之和」练习把前缀压缩为哈希表，再做「无重复字符的最长子串」，比较两道题在遇到重复值时的处理。做图论时可将「岛屿数量」和「课程表」放在一起，区分连通分量与有向环。最后看[十道代表题的双实现对比](本地对比.md)，结合输入分布判断时间与空间的取舍。

## 本地测试

本目录的实现可独立运行。使用 Python 3.10 或更高版本，在当前目录执行以下命令。测试只依赖标准库，离线构造链表、树与设计题操作序列。官方编辑器会提供题面定义的节点类。

```bash
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
```

测试使用公开样例输入和独立构造的补充输入，按题意判断结果。允许多个解的题目会检查答案是否合法或是否达到目标。计时结果仅用于本机比较。官方击败百分比需要核对本人账号、题目、语言、提交源码和判题详情。


## 哈希

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [1. 两数之和](problems/0001-two-sum/README.md) | 简单 | 先查补数，再登记下标 | 官方通过 | 100.00% |
| [49. 字母异位词分组](problems/0049-group-anagrams/README.md) | 中等 | 用排序后的短字符串作键 | 官方通过 | 31.84% |
| [128. 最长连续序列](problems/0128-longest-consecutive-sequence/README.md) | 中等 | 只从没有前驱的数字开始扩展 | 官方通过 | 77.49% |

</div>

## 双指针

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [283. 移动零](problems/0283-move-zeroes/README.md) | 简单 | 从第一个零开始填补空位 | 官方通过 | 87.39% |
| [11. 盛最多水的容器](problems/0011-container-with-most-water/README.md) | 中等 | 跳过所有无法抬高短边的位置 | 官方通过 | 98.66% |
| [15. 三数之和](problems/0015-3sum/README.md) | 中等 | 按符号拆分，用不同数值配对 | 官方通过 | 99.97% |
| [42. 接雨水](problems/0042-trapping-rain-water/README.md) | 困难 | 按两侧已知最高墙中较低的一侧结算 | 官方通过 | 86.81% |

</div>

## 滑动窗口

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [3. 无重复字符的最长子串](problems/0003-longest-substring-without-repeating-characters/README.md) | 中等 | 按字符的上次位置跳过冲突 | 官方通过 | 99.96% |
| [438. 找到字符串中所有字母异位词](problems/0438-find-all-anagrams-in-a-string/README.md) | 中等 | 固定窗口比较字母频次 | 官方通过 | 94.39% |

</div>

## 子串

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [560. 和为 K 的子数组](problems/0560-subarray-sum-equals-k/README.md) | 中等 | 按出现次数记录前缀和 | 官方通过 | 97.00% |
| [239. 滑动窗口最大值](problems/0239-sliding-window-maximum/README.md) | 困难 | 用非递增队列直接保存候选值 | 官方通过 | 87.43% |
| [76. 最小覆盖子串](problems/0076-minimum-window-substring/README.md) | 困难 | 用定长计数表维护窗口缺口 | 官方通过 | 100.00% |

</div>

## 普通数组

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [53. 最大子数组和](problems/0053-maximum-subarray/README.md) | 中等 | 只保留以当前位置结尾的最佳和 | 官方通过 | 98.74% |
| [56. 合并区间](problems/0056-merge-intervals/README.md) | 中等 | 只按起点排序并复用区间 | 官方通过 | 90.40% |
| [189. 轮转数组](problems/0189-rotate-array/README.md) | 中等 | 沿下标置换的环搬运元素 | 官方通过 | 67.66% |
| [238. 除了自身以外数组的乘积](problems/0238-product-of-array-except-self/README.md) | 中等 | 将左右两侧的积相乘 | 官方通过 | 74.50% |
| [41. 缺失的第一个正数](problems/0041-first-missing-positive/README.md) | 困难 | 借用元素的符号位记录存在性 | 官方通过 | 50.15% |

</div>

## 矩阵

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [73. 矩阵置零](problems/0073-set-matrix-zeroes/README.md) | 中等 | 借用首行和首列记录清零标记 | 官方通过 | 62.03% |
| [54. 螺旋矩阵](problems/0054-spiral-matrix/README.md) | 中等 | 按行批量写入螺旋层 | 官方通过 | 100.00% |
| [48. 旋转图像](problems/0048-rotate-image/README.md) | 中等 | 先上下翻转，再对主对角线转置 | 官方通过 | 100.00% |
| [240. 搜索二维矩阵 II](problems/0240-search-a-2d-matrix-ii/README.md) | 中等 | 按行二分并缩小可选列范围 | 官方通过 | 41.86% |

</div>

## 链表

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [160. 相交链表](problems/0160-intersection-of-two-linked-lists/README.md) | 简单 | 换头遍历抵消两段长度差 | 官方通过 | 69.86% |
| [206. 反转链表](problems/0206-reverse-linked-list/README.md) | 简单 | 多重赋值保持后继引用 | 官方通过 | 100.00% |
| [234. 回文链表](problems/0234-palindrome-linked-list/README.md) | 简单 | 反转后半段比较，结束后恢复 | 官方通过 | 71.78% |
| [141. 环形链表](problems/0141-linked-list-cycle/README.md) | 简单 | 在环中比较两指针的相对位移 | 官方通过 | 86.83% |
| [142. 环形链表 II](problems/0142-linked-list-cycle-ii/README.md) | 中等 | 相遇后从头再走一次定位入口 | 官方通过 | 67.41% |
| [21. 合并两个有序链表](problems/0021-merge-two-sorted-lists/README.md) | 简单 | 用尾指针逐个接入较小的表头 | 官方通过 | 100.00% |
| [2. 两数相加](problems/0002-add-two-numbers/README.md) | 中等 | 先处理对齐数位，再处理剩余进位 | 官方通过 | 69.55% |
| [19. 删除链表的倒数第 N 个结点](problems/0019-remove-nth-node-from-end-of-list/README.md) | 中等 | 让快指针先走 n 步 | 官方通过 | 100.00% |
| [24. 两两交换链表中的节点](problems/0024-swap-nodes-in-pairs/README.md) | 中等 | 直接连接相邻的节点对 | 官方通过 | 100.00% |
| [25. K 个一组翻转链表](problems/0025-reverse-nodes-in-k-group/README.md) | 困难 | 确认整组存在后再反转 | 官方通过 | 45.07% |
| [138. 随机链表的复制](problems/0138-copy-list-with-random-pointer/README.md) | 中等 | 把副本临时插在原节点之后 | 官方通过 | 43.57% |
| [148. 排序链表](problems/0148-sort-list/README.md) | 中等 | 收集节点引用后使用内建稳定排序 | 官方通过 | 95.55% |
| [23. 合并 K 个升序链表](problems/0023-merge-k-sorted-lists/README.md) | 困难 | 小根堆只保存每条链的首个候选 | 官方通过 | 72.32% |
| [146. LRU 缓存](problems/0146-lru-cache/README.md) | 中等 | 手写双向链表并复用淘汰节点 | 官方通过 | 85.36% |

</div>

## 二叉树

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [94. 二叉树的中序遍历](problems/0094-binary-tree-inorder-traversal/README.md) | 简单 | 用中序前驱的空右指针保存回程 | 官方通过 | 100.00% |
| [104. 二叉树的最大深度](problems/0104-maximum-depth-of-binary-tree/README.md) | 简单 | 在显式栈里携带深度 | 官方通过 | 100.00% |
| [226. 翻转二叉树](problems/0226-invert-binary-tree/README.md) | 简单 | 逐个节点交换两棵子树 | 官方通过 | 100.00% |
| [101. 对称二叉树](problems/0101-symmetric-tree/README.md) | 简单 | 成对比较镜像位置 | 官方通过 | 100.00% |
| [543. 二叉树的直径](problems/0543-diameter-of-binary-tree/README.md) | 简单 | 把后序高度保存在连续栈中 | 官方通过 | 87.61% |
| [102. 二叉树的层序遍历](problems/0102-binary-tree-level-order-traversal/README.md) | 中等 | 当前层与下一层分别存放 | 官方通过 | 100.00% |
| [108. 将有序数组转换为二叉搜索树](problems/0108-convert-sorted-array-to-binary-search-tree/README.md) | 简单 | 每次取有序区间中点 | 官方通过 | 100.00% |
| [98. 验证二叉搜索树](problems/0098-validate-binary-search-tree/README.md) | 中等 | 在栈中携带祖先给出的开区间 | 官方通过 | 100.00% |
| [230. 二叉搜索树中第 K 小的元素](problems/0230-kth-smallest-element-in-a-bst/README.md) | 中等 | 中序访问第 k 次立即停止 | 官方通过 | 100.00% |
| [199. 二叉树的右视图](problems/0199-binary-tree-right-side-view/README.md) | 中等 | 每层保留右侧优先遍历时的第一个节点 | 官方通过 | 100.00% |
| [114. 二叉树展开为链表](problems/0114-flatten-binary-tree-to-linked-list/README.md) | 中等 | 把旧右子树接到左子树的最右端 | 官方通过 | 100.00% |
| [105. 从前序与中序遍历序列构造二叉树](problems/0105-construct-binary-tree-from-preorder-and-inorder-traversal/README.md) | 中等 | 用中序游标判断何时从左子树返回 | 官方通过 | 90.52% |
| [437. 路径总和 III](problems/0437-path-sum-iii/README.md) | 中等 | 只统计当前根路径上的前缀和 | 官方通过 | 68.93% |
| [236. 二叉树的最近公共祖先](problems/0236-lowest-common-ancestor-of-a-binary-tree/README.md) | 中等 | 后序合并两个目标的出现标记 | 官方通过 | 54.41% |
| [124. 二叉树中的最大路径和](problems/0124-binary-tree-maximum-path-sum/README.md) | 困难 | 逆序遍历并用栈保存分支贡献 | 官方通过 | 93.14% |

</div>

## 图论

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [200. 岛屿数量](problems/0200-number-of-islands/README.md) | 中等 | 发现陆地时立刻标记 | 官方通过 | 96.83% |
| [994. 腐烂的橘子](problems/0994-rotting-oranges/README.md) | 中等 | 把所有初始腐烂的橘子作为同一层起点 | 官方通过 | 80.41% |
| [207. 课程表](problems/0207-course-schedule/README.md) | 中等 | 逐步消去入度为零的课程 | 官方通过 | 86.41% |
| [208. 实现 Trie (前缀树)](problems/0208-implement-trie-prefix-tree/README.md) | 中等 | 在前缀树路径末尾单独标记完整单词 | 官方通过 | 97.81% |

</div>

## 回溯

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [46. 全排列](problems/0046-permutations/README.md) | 中等 | 交换一个候选到当前位置再递归 | 官方通过 | 100.00% |
| [78. 子集](problems/0078-subsets/README.md) | 中等 | 按子集大小枚举组合 | 官方通过 | 100.00% |
| [17. 电话号码的字母组合](problems/0017-letter-combinations-of-a-phone-number/README.md) | 中等 | 逐位做字母集合的笛卡尔积 | 官方通过 | 100.00% |
| [39. 组合总和](problems/0039-combination-sum/README.md) | 中等 | 只沿不下降的候选下标搜索 | 官方通过 | 92.46% |
| [22. 括号生成](problems/0022-generate-parentheses/README.md) | 中等 | 只扩展右括号不超过左括号的前缀 | 官方通过 | 100.00% |
| [79. 单词搜索](problems/0079-word-search/README.md) | 中等 | 在当前路径内标记访问并回滚 | 官方通过 | 100.00% |
| [131. 分割回文串](problems/0131-palindrome-partitioning/README.md) | 中等 | 先枚举回文区间，再按起点选择下一段 | 官方通过 | 99.58% |
| [51. N 皇后](problems/0051-n-queens/README.md) | 困难 | 用列和两类对角线的位集合筛选 | 官方通过 | 99.96% |

</div>

## 二分查找

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [35. 搜索插入位置](problems/0035-search-insert-position/README.md) | 简单 | 找第一个不小于目标的位置 | 官方通过 | 100.00% |
| [74. 搜索二维矩阵](problems/0074-search-a-2d-matrix/README.md) | 中等 | 把矩阵看成虚拟有序数组 | 官方通过 | 100.00% |
| [34. 在排序数组中查找元素的第一个和最后一个位置](problems/0034-find-first-and-last-position-of-element-in-sorted-array/README.md) | 中等 | 分别寻找等值段的左边界和右开边界 | 官方通过 | 100.00% |
| [33. 搜索旋转排序数组](problems/0033-search-in-rotated-sorted-array/README.md) | 中等 | 利用旋转后仍然有序的半区间 | 官方通过 | 100.00% |
| [153. 寻找旋转排序数组中的最小值](problems/0153-find-minimum-in-rotated-sorted-array/README.md) | 中等 | 比较中点和右端来保留最小值 | 官方通过 | 100.00% |
| [4. 寻找两个正序数组的中位数](problems/0004-median-of-two-sorted-arrays/README.md) | 困难 | 二分较短数组的分割位置 | 官方通过 | 100.00% |

</div>

## 栈

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [20. 有效的括号](problems/0020-valid-parentheses/README.md) | 简单 | 把实际读到的左括号保存在栈中 | 官方通过 | 100.00% |
| [155. 最小栈](problems/0155-min-stack/README.md) | 中等 | 用第二个栈保留历次最小值 | 官方通过 | 75.27% |
| [394. 字符串解码](problems/0394-decode-string/README.md) | 中等 | 把每层的重复次数与外部片段一起压栈 | 官方通过 | 100.00% |
| [739. 每日温度](problems/0739-daily-temperatures/README.md) | 中等 | 用单调栈等待第一次更高的温度 | 官方通过 | 65.62% |
| [84. 柱状图中最大的矩形](problems/0084-largest-rectangle-in-histogram/README.md) | 困难 | 同高柱只保留最早的可用起点 | 官方通过 | 99.98% |

</div>

## 堆

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [215. 数组中的第K个最大元素](problems/0215-kth-largest-element-in-an-array/README.md) | 中等 | 密集值域计数，稀疏值域二分 | 官方通过 | 99.88% |
| [347. 前 K 个高频元素](problems/0347-top-k-frequent-elements/README.md) | 中等 | 按出现次数分桶后从高到低取值 | 官方通过 | 85.75% |
| [295. 数据流的中位数](problems/0295-find-median-from-data-stream/README.md) | 困难 | 用两个堆维护有序分割 | 官方通过 | 93.43% |

</div>

## 贪心算法

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [121. 买卖股票的最佳时机](problems/0121-best-time-to-buy-and-sell-stock/README.md) | 简单 | 保存卖出日之前的最低买价 | 官方通过 | 96.74% |
| [55. 跳跃游戏](problems/0055-jump-game/README.md) | 中等 | 从末尾反推最近的可达位置 | 官方通过 | 98.25% |
| [45. 跳跃游戏 II](problems/0045-jump-game-ii/README.md) | 中等 | 把每次跳跃可达的位置压缩成一层 | 官方通过 | 92.07% |
| [763. 划分字母区间](problems/0763-partition-labels/README.md) | 中等 | 用每个字符的最后位置扩展分段 | 官方通过 | 95.08% |

</div>

## 动态规划

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [70. 爬楼梯](problems/0070-climbing-stairs/README.md) | 简单 | 按最后一步拆分，只保留两个状态 | 官方通过 | 100.00% |
| [118. 杨辉三角](problems/0118-pascals-triangle/README.md) | 简单 | 由上一行相邻两项相加得到下一行 | 官方通过 | 100.00% |
| [198. 打家劫舍](problems/0198-house-robber/README.md) | 中等 | 跳过当前房屋或隔一间接上收益 | 官方通过 | 100.00% |
| [279. 完全平方数](problems/0279-perfect-squares/README.md) | 中等 | 用平方和定理把候选个数限制为四类 | 官方通过 | 100.00% |
| [322. 零钱兑换](problems/0322-coin-change/README.md) | 中等 | 先约去公因子，再做完全背包 | 官方通过 | 99.29% |
| [139. 单词拆分](problems/0139-word-break/README.md) | 中等 | 只从可切分前缀尝试可能的词长 | 官方通过 | 100.00% |
| [300. 最长递增子序列](problems/0300-longest-increasing-subsequence/README.md) | 中等 | 每种长度只保存最小可能结尾 | 官方通过 | 92.53% |
| [152. 乘积最大子数组](problems/0152-maximum-product-subarray/README.md) | 中等 | 同时保留最大与最小的结尾乘积 | 官方通过 | 97.02% |
| [416. 分割等和子集](problems/0416-partition-equal-subset-sum/README.md) | 中等 | 用整数的每一位表示一个可达和 | 官方通过 | 99.41% |
| [32. 最长有效括号](problems/0032-longest-valid-parentheses/README.md) | 困难 | 用未配对下标直接量出合法后缀 | 官方通过 | 78.35% |

</div>

## 多维动态规划

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [62. 不同路径](problems/0062-unique-paths/README.md) | 中等 | 选择向下移动出现在哪些步 | 官方通过 | 100.00% |
| [64. 最小路径和](problems/0064-minimum-path-sum/README.md) | 中等 | 预处理首行首列后就地更新路径代价 | 官方通过 | 96.14% |
| [5. 最长回文子串](problems/0005-longest-palindromic-substring/README.md) | 中等 | 利用镜像半径跳过已经确认的回文区域 | 官方通过 | 98.78% |
| [1143. 最长公共子序列](problems/1143-longest-common-subsequence/README.md) | 中等 | 用位集合保存 LCS 行的增量 | 官方通过 | 99.98% |
| [72. 编辑距离](problems/0072-edit-distance/README.md) | 中等 | 一行数组保留编辑距离的三种前驱 | 官方通过 | 96.47% |

</div>

## 技巧

<div align="center">

| 题目 | 难度 | 关键步骤 | 中国站 | 时间击败 |
| --- | --- | --- | --- | --- |
| [136. 只出现一次的数字](problems/0136-single-number/README.md) | 简单 | 对所有整数做异或归约 | 官方通过 | 67.71% |
| [169. 多数元素](problems/0169-majority-element/README.md) | 简单 | 用频数表直接取最高频项 | 官方通过 | 57.73% |
| [75. 颜色分类](problems/0075-sort-colors/README.md) | 中等 | 用三个指针维护已分区与未知区 | 官方通过 | 100.00% |
| [31. 下一个排列](problems/0031-next-permutation/README.md) | 中等 | 在最靠右的可增位置做最小提升 | 官方通过 | 100.00% |
| [287. 寻找重复数](problems/0287-find-the-duplicate-number/README.md) | 中等 | 把数组看成从下标到数值的函数图 | 官方通过 | 60.35% |

</div>
